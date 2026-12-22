"""Fleet decisions, independent of clocks, executors and descriptor numbers."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from swarmlab.core.itf import Snapshot


def reason_after(current: str, requested: str, fatal: str) -> str:
    return requested if requested == fatal else current or requested


def exit_code(reason: str, fatal: str) -> int:
    return 2 if reason == fatal else 0


def drain(phase: str, *, stop: bool, force: bool = False) -> str:
    if phase in ("stopped", "escalated"):
        return phase
    if force:
        return "escalated"
    return "draining_stop" if stop or phase == "draining_stop" else "draining_normal"


def may_publish(*, cancelled: bool, published: bool = False) -> bool:
    return not (cancelled or published)


def claim_reader(owner: str, claimant: str) -> str:
    return claimant if owner == "none" else owner


def can_recover_batch(*, owned_by_live_writer: bool, linked: bool) -> bool:
    return linked and not owned_by_live_writer


def pending_disposition(*, cancelled: bool, committed: bool) -> str:
    if committed:
        return "cleanup_committed"
    return "discard" if cancelled else "keep_recoverable"


@dataclass(frozen=True)
class Fleet:
    phase: str = "running"
    reason: str = "none"
    fatal: bool = False
    overridden: bool = False
    grace: bool = False
    code: int = 0
    work: str = "idle"
    spool: str = "none"
    usage: int = 0
    receipts: int = 0
    pipe_open: bool = True
    reader_owner: str = "none"
    reader_closed: int = 0

    @property
    def pending(self) -> bool:
        return self.work in ("queued", "verifying_async", "verifying_sync", "waiting_relay")


class Lifecycle:
    def initial(self) -> Fleet:
        return Fleet()

    def project(self, state: Fleet) -> Snapshot:
        return {"s": asdict(state)}

    def actions(self, state: Fleet) -> Iterable[str]:
        if state.pipe_open:
            yield from ("dispatcher", "cleanup")
            if state.reader_owner != "none":
                yield "close"
        if state.spool == "recoverable":
            yield "recover"
        if state.phase == "stopped":
            yield "stutter"
            return
        if state.phase == "running":
            yield "normal"
            if not state.usage:
                yield from ("queued", "verifying_sync")
        if state.work == "queued":
            yield "start"
        elif state.work in ("verifying_async", "verifying_sync"):
            yield "waiting_relay"
        elif state.work == "waiting_relay":
            yield from ("publish", "publish_uncleaned", "infrastructure_timeout")
        yield from ("signal", "budget", "strict_jail_error")
        if state.phase == "draining_stop":
            yield "force"
        if state.phase != "running" and not state.pending:
            yield "finish"

    def step(self, state: Fleet, action: str) -> Fleet:
        if action not in self.actions(state):
            raise ValueError(action)
        match action:
            case "stutter":
                return state
            case "queued" | "verifying_sync":
                return replace(state, work=action, usage=1)
            case "waiting_relay":
                return replace(state, work="waiting_relay", spool="owned")
            case "infrastructure_timeout":
                return replace(state, work="infrastructure_timeout", spool="recoverable")
            case "start":
                return replace(state, work="verifying_async")
            case "publish":
                return replace(
                    state,
                    work="published",
                    spool="none",
                    receipts=state.receipts + 1,
                    grace=state.reason in ("signal", "budget"),
                )
            case "publish_uncleaned":
                return replace(
                    state,
                    work="published",
                    spool="recoverable",
                    receipts=state.receipts + 1,
                    grace=state.reason in ("signal", "budget"),
                )
            case "recover":
                if state.work == "published":
                    return replace(state, spool="none")
                return replace(
                    state,
                    work="recovered",
                    spool="none",
                    receipts=state.receipts + 1,
                )
            case "normal" | "force":
                force = action == "force"
                return replace(
                    state,
                    phase=drain(state.phase, stop=force, force=force),
                    work="cancelled" if force and state.pending else state.work,
                    spool="none" if force and state.pending else state.spool,
                )
            case "dispatcher" | "cleanup":
                return replace(state, reader_owner=claim_reader(state.reader_owner, action))
            case "close":
                return replace(state, pipe_open=False, reader_closed=state.reader_closed + 1)
            case "finish":
                return replace(state, phase="stopped")
            case _:
                fatal = "strict_jail_error"
                current = "" if state.reason == "none" else state.reason
                reason = reason_after(current, action, fatal)
                return replace(
                    state,
                    phase=drain(state.phase, stop=True),
                    reason=reason,
                    code=exit_code(reason, fatal),
                    fatal=state.fatal or action == fatal,
                    overridden=state.overridden
                    or (action == fatal and current in ("budget", "signal")),
                )
