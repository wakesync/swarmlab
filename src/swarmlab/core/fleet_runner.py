"""Fleet decisions, independent of clocks, executors and descriptor numbers."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from swarmlab.core.itf import Snapshot


def reason_after(current: str, requested: str, *ranked: str) -> str:
    """The strongest reason wins, else the first. ``ranked`` lists the strongest first."""
    return next((r for r in ranked if r in (current, requested)), current or requested)


def exit_code(reason: str, fatal: str) -> int:
    return 2 if reason == fatal else 0


def drain(phase: str, *, stop: bool, force: bool = False) -> str:
    if phase in ("stopped", "escalated"):
        return phase
    if force:
        return "escalated"
    return "draining_stop" if stop or phase == "draining_stop" else "draining_normal"


def may_publish(
    *,
    cancelled: bool,
    published: bool = False,
    replaced: bool = False,
    begun: bool = True,
    expired: bool = False,
    complete: bool = False,
) -> bool:
    """A replaced runner may publish only a verification it had begun and completed in time."""
    return not (cancelled or published or (replaced and not begun) or (expired and not complete))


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
    replaced: bool = False
    begun: bool = False  # A verify request was sent.
    expired: bool = False
    late: int = 0  # Published after the replacement (1) or after its time limit (2).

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
        if not state.replaced:
            yield "replace"
        elif state.phase == "draining_stop" and not state.expired:
            yield "expire"
        if state.work == "queued":
            yield "start"
        elif state.work in ("verifying_async", "verifying_sync"):
            yield from ("waiting_admission", "ended")
            if may_publish(cancelled=False, replaced=state.replaced, begun=state.begun):
                yield "committing"
            if not (state.begun or state.replaced):
                yield "begin"
        elif state.work == "waiting_admission":
            yield from ("admit", "infrastructure_timeout")
        elif state.work == "committing":
            yield "infrastructure_error"
            if may_publish(
                cancelled=False,
                replaced=state.replaced,
                begun=state.begun,
                expired=state.expired,
                complete=True,
            ):
                yield from ("published", "uncertain")
            else:
                yield "ended"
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
            case "ended" if state.replaced and not state.begun:
                return replace(state, work="dropped", held=False)
            case "waiting_admission" | "ended" | "infrastructure_timeout":
                return replace(state, work=action, held=False)
            case "begin":
                return replace(state, begun=True)
            case "expire":
                cut = state.cancellable and state.work != "committing"
                terminal = "cut" if state.begun else "dropped"
                return replace(state, expired=True, work=terminal if cut else state.work)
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
                    grace=state.reason in ("signal", "budget", "replaced"),
                    late=int(state.replaced) + int(state.expired),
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
                requested = "replaced" if action == "replace" else action
                reason = reason_after(current, requested, fatal, "replaced")
                return replace(
                    state,
                    phase=drain(state.phase, stop=True),
                    reason=reason,
                    code=exit_code(reason, fatal),
                    fatal=state.fatal or action == fatal,
                    overridden=state.overridden
                    or (action == fatal and current in ("budget", "signal", "replaced")),
                    replaced=state.replaced or action == "replace",
                )
