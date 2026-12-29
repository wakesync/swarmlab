"""Pure patch decisions and short fleet observation windows. No shared gate state."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from swarmlab.core.itf import Snapshot


def fallback_allowed(*, strict: bool, opted_in: bool, dedicated: bool) -> bool:
    return opted_in and not (strict or dedicated)


def signal_request(seen: bool) -> tuple[bool, bool]:
    """Force this stop, remember delivery for the next nonzero pipe byte."""
    return seen, True


def preflight_mode(policy: str, *, rust: bool, force_pin: bool, declared: bool) -> str:
    if policy == "none":
        return "pin" if rust or force_pin else "skip"
    if policy == "static":
        return "declaredPin" if declared else "pin"
    return "tree" if declared or policy == "ensures" else "optionalTree"


def preflight_result(observation: str) -> str:
    return {"ready": "eligible", "io": "retry", "invalid": "blocked"}[observation]


def target_result(observation: str) -> str:
    return "vacuous" if observation == "missing" else "clear"


@dataclass(frozen=True)
class State:
    phase: str = "start"
    family: str = ""
    policy: str = ""
    passed: int = 0
    cause: str = ""
    decision: str = ""


# Successful stage bits preserve the executed prefix, including checks with no I/O.
_CHECKS = {
    "guard": (1, ("guardRejected",)),
    "inline": (2, ("changed",)),
    "builtin": (4, ("fpViolation",)),
    "rust": (8, ("apply", "protected", "rustViolation", "longPath", "unreadable")),
    "configured": (16, ("staticViolation",)),
    "base": (32, ("invalidBase", "unreadable")),
    "patched": (64, ("weakPatch", "unreadable")),
}
_HOSTILE = ("guardRejected", "changed", "apply", "protected")
_ERRORS = ("length", "longPath", "invalidBase", "unreadable", "scan")


def rejection(observation: str) -> str:
    if observation in _HOSTILE:
        return "hostile"
    return "error" if observation in _ERRORS else "vacuous"


def inspection(*, fp2: bool, rust: bool, touches_rust: bool, policy: str) -> State:
    family = ("rustPatch" if touches_rust else "rustPlain") if rust else ("fp" if fp2 else "plain")
    return State("guard", family, policy)


def _after(s: State) -> str:
    if s.phase == "guard" and s.family != "plain":
        return "inline"
    if s.phase == "inline":
        return "builtin"
    if s.phase == "builtin" and s.family == "rustPatch":
        return "rust"
    if s.phase in ("guard", "builtin", "rust") and s.policy != "none":
        return "configured"
    if s.phase == "configured" and s.policy in ("baseOnly", "workspace"):
        return "base"
    if s.phase == "base" and s.policy == "workspace":
        return "patched"
    return "primary"


_PREFLIGHT = {
    "optional": ("none", False, False, False),
    "forced": ("none", False, True, False),
    "rustPin": ("none", True, False, False),
    "staticPin": ("static", False, False, True),
    "cheats": ("baseOnly", False, False, False),
    "declared": ("baseOnly", False, False, True),
    "required": ("ensures", False, False, False),
}
_FAMILIES = ("plain", "fp", "rustPlain", "rustPatch")
_POLICIES = ("none", "static", "baseOnly", "workspace")
_OPTIONS = ("node", "host", "strictNode", "strictHost", "dedicated", "disabled")


def observations(s: State) -> tuple[str, ...]:
    if s.phase == "start":
        return (*_FAMILIES, *_PREFLIGHT, *_OPTIONS, "dispatch")
    if s.phase == "profile":
        return _POLICIES
    if s.phase == "preflight":
        return ("ready", "io", "invalid")
    if s.phase in _CHECKS:
        length = ("length",) if s.phase == "guard" and s.family in _FAMILIES[2:] else ()
        return ("ok", "scan", *_CHECKS[s.phase][1], *length)
    if s.phase == "primary":
        return ("usable", "failed")
    if s.phase == "output":
        return ("absent", "matched", "missing")
    if s.phase == "dispatch":
        return ("byte", "eof") if s.passed < 2 else ("eof",)
    return ()


def transition(s: State, event: str) -> State:
    """Refused observations preserve identity. Accepted events always advance."""
    if event not in observations(s):
        return s
    if s.phase == "start":
        if event in _PREFLIGHT:
            policy, rust, force, declared = _PREFLIGHT[event]
            mode = preflight_mode(policy, rust=rust, force_pin=force, declared=declared)
            if mode == "skip":
                return State("done", event, mode, decision="eligible")
            return State("preflight", event, mode)
        if event in _OPTIONS:
            allowed = fallback_allowed(
                strict=event in ("strictNode", "strictHost"),
                opted_in=event != "disabled",
                dedicated=event == "dedicated",
            )
            return State("done", event, decision="allow" if allowed else "deny")
        return State("dispatch") if event == "dispatch" else State("profile", event)
    if s.phase == "profile":
        return inspection(
            fp2=s.family != "plain",
            rust=s.family in _FAMILIES[2:],
            touches_rust=s.family == "rustPatch",
            policy=event,
        )
    if s.phase == "dispatch":
        if event == "eof":
            return replace(s, phase="done", cause=event)
        force, seen = signal_request(s.passed > 0)
        return replace(s, passed=s.passed + int(seen), decision="force" if force else "grace")
    if s.phase in _CHECKS and event == "ok":
        return replace(s, phase=_after(s), passed=s.passed + _CHECKS[s.phase][0])
    if s.phase == "primary" and event == "usable":
        return replace(s, phase="output", cause=event, passed=s.passed + 128)
    if s.phase == "primary":
        decision = "blocked"
    elif s.phase == "output":
        decision = target_result(event)
    elif s.phase == "preflight":
        decision = preflight_result(event)
    else:
        decision = rejection(event)
    return replace(s, phase="done", cause=event, decision=decision)


class Lifecycle:
    def initial(self) -> State:
        return State()

    def actions(self, state: State) -> Iterable[str]:
        yield from observations(state)
        yield "ok" if state.phase == "output" else "matched"  # out of order

    def step(self, state: State, action: str) -> State:
        return transition(state, action)

    def project(self, state: State) -> Snapshot:
        return {"s": asdict(state)}
