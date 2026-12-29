"""One registered RLVR environment. The host serializes events and makes the remote calls."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Env:
    turns: int = 0
    frozen: bool = False  # No further command: finished, out of turns or scored once.
    call: str = ""  # The remote call in flight: guest, diff, verify, publish or delete.
    evidence: str = "none"  # none, pending (verified, not published) or scored.
    closing: bool = False
    registered: bool = True
    quiet: bool = False  # A full idle period has passed since the last operation.


@dataclass(frozen=True)
class Outcome:
    accepted: bool
    post: Env
    touch: bool = False  # The host restarts its idle clock now.


def transition(s: Env, op: str, *, limit: int) -> Outcome:
    """Decide one event. A refused event changes nothing.

    An accepted ``step`` or ``score`` that leaves ``call`` empty runs nothing: the
    episode is over, or the saved score is the answer.
    """
    # Idle time restarts when an operation starts and again when it ends.
    fresh = replace(s, call="", quiet=False)
    post: Env | None = None
    touch = False
    match op:
        case "tick" if s.registered:
            post = replace(s, quiet=True)
        case "step" if s.registered and not s.closing and not s.call:
            post, touch = replace(fresh, call="" if s.frozen else "guest"), True
        case "step_ok" | "step_finish" if s.call == "guest":
            turns = s.turns + 1
            frozen = op == "step_finish" or turns >= limit
            post, touch = replace(fresh, turns=turns, frozen=frozen), True
        case "score" if s.registered and not s.closing and not s.call:
            call = {"none": "diff", "pending": "publish", "scored": ""}[s.evidence]
            post, touch = replace(fresh, call=call, frozen=True), True
        case "diff_ok" if s.call == "diff":
            post = replace(s, call="verify")
        case "verified" if s.call == "verify":
            post = replace(s, call="publish", evidence="pending")
        case "diff_final" if s.call == "diff":
            post, touch = replace(fresh, evidence="scored"), True
        case "commit" if s.call == "publish":
            post, touch = replace(fresh, evidence="scored"), True
        case "fail" if s.call:
            post, touch = fresh, True
        case "deleted" if s.call == "delete":
            post, touch = fresh, True
        case "close" if s.registered and not s.closing:
            post = replace(s, closing=True)
        case "drain" if s.registered and s.closing and not s.call:
            post = replace(s, call="delete", registered=False)
        case "reap" if s.registered and not s.closing and s.quiet and not s.call:
            post = replace(s, call="delete", registered=False, closing=True)
        case _:
            pass
    return Outcome(False, s) if post is None else Outcome(True, post, touch)
