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


@dataclass(frozen=True)
class Fleet:
    phase: str = "running"
    reason: str = "none"
    fatal: bool = False
    overridden: bool = False
    grace: bool = False
    code: int = 0
    work: str = "idle"
    usage: int = 0
    held: bool = False
    visible: int = 0
    receipts: int = 0
    pipe_open: bool = True
    reader_owner: str = "none"
    reader_closed: int = 0

    @property
    def cancellable(self) -> bool:
        return self.work in (
            "queued",
            "verifying_async",
            "verifying_sync",
            "waiting_admission",
            "committing",
        )

    @property
    def pending(self) -> bool:
        return self.cancellable or self.work == "uncertain"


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
            yield from ("waiting_admission", "ended", "committing")
        elif state.work == "waiting_admission":
            yield from ("admit", "infrastructure_timeout")
        elif state.work == "committing":
            yield from ("published", "uncertain", "infrastructure_error")
        elif state.work == "uncertain":
            yield "lookup"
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
            case "waiting_admission" | "ended" | "infrastructure_timeout":
                return replace(state, work=action)
            case "start" | "admit":
                return replace(state, work="verifying_async")
            case "committing":
                return replace(state, work=action, held=True)
            case "published" | "uncertain":
                # COMMIT shows the whole batch, even when it then reports an error.
                return replace(
                    state,
                    work=action,
                    held=action == "uncertain",
                    visible=2,
                    receipts=state.receipts + 1,
                    grace=state.reason in ("signal", "budget"),
                )
            case "infrastructure_error":
                return replace(state, work=action, held=False)
            case "lookup":
                return replace(state, work="published", held=False)
            case "normal" | "force":
                force = action == "force"
                return replace(
                    state,
                    phase=drain(state.phase, stop=force, force=force),
                    work="cancelled" if force and state.cancellable else state.work,
                    held=state.held and not (force and state.cancellable),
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
