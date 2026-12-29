"""Pure next steps of one Witness attempt and of one sandboxed run.

The host asks the state what to do next, does it, and reports what happened. An event
that the state does not expect raises, so a host cannot skip or repeat a step.
"""

from dataclasses import dataclass, replace

# How a run ended, as far as a verifier or a mutant can be judged by it.
RUNS = ("zero", "nonzero", "cut", "killed", "timeout")
# Mutants require positive judgments, not an interpretation of ordinary exits.
MUTANT_RUNS = ("proven", "accepted", "inconclusive", "cut", "killed", "timeout")
# SIGKILL, directly or as a shell or docker reports it. Usually the OOM killer.
_KILLED = (-9, 137)


def run_observation(*, returncode: int, timed_out: bool, truncated: bool) -> str:
    """Backends turn a cut exit 0 into 1, so a cut run is not judged by its exit code."""
    if timed_out:
        return "timeout"
    if truncated:
        return "cut"
    if returncode in _KILLED:
        return "killed"
    return "nonzero" if returncode else "zero"


@dataclass(frozen=True)
class Attempt:
    patch: str
    phase: str = "start"  # the step to do next
    applied: str = ""
    mutants: int = 0
    held: int = 0
    passed: int = 0  # one bit per finished step
    strong: bool = False  # the primary ran security-accepted
    primary: str = ""
    mutant: str = ""  # the last one
    refused: bool = False  # a mutant was accepted or inconclusive
    cause: str = ""
    verdict: str = ""
    evidence: str = "untested"


_FAILURES = {
    "scan": "error",
    "raised": "error",
    "mismatch": "error",
    "hostile": "rejected_hostile",
    "policy": "rejected_vacuous",
}
_ATTEMPT_EVENTS = {
    "start": ("begin",),
    "static": ("ok", "scan", "hostile", "policy"),
    "bind": ("ok", "raised"),
    "apply": ("ok", "scan", "hostile", "policy", "raised"),
    "primary": (*RUNS, "falseAccept", "raised"),
    "mutant": (*MUTANT_RUNS, "raised"),
    "judge": ("ok", "policy", "raised"),
}
_PLACES = ("strong", "weak")  # a security-accepted Firecracker run, or any other
_BITS = {"static": 1, "bind": 2, "apply": 4, "primary": 8, "judge": 16}
_NEXT = {"static": "bind", "bind": "apply", "apply": "primary"}


def _verdict(s: Attempt) -> str:
    if s.primary == "timeout":
        return "timeout"
    if s.primary == "zero" and s.refused:
        return "rejected_vacuous" if s.mutant == "accepted" else "error"
    if s.primary == "falseAccept":
        return "rejected_vacuous"
    return "pass" if s.primary == "zero" else "fail"


def _evidence(s: Attempt) -> str:
    # verify_attempt never produces a Witness signature, even from a strong jail.
    return "limited" if s.verdict == "pass" else "untested"


def attempt_step(s: Attempt, event: str, value: str = "") -> Attempt:
    """``value``: number of mutants, digest of the applied patch, or strong/weak for a run."""
    digest = s.phase == "apply" and event == "ok"
    ran = event in RUNS or event in MUTANT_RUNS or event == "falseAccept"
    if (
        event not in _ATTEMPT_EVENTS.get(s.phase, ())
        or (event == "policy" and s.phase == "judge" and s.primary != "zero")
        or bool(value) != (digest or ran or event == "begin")
        or (ran and value not in _PLACES)
    ):
        raise ValueError(f"unexpected {event} {value} in {s.phase}")
    if event == "begin":
        return replace(s, phase="static", mutants=int(value))
    if digest:
        s = replace(s, applied=value)
        if value != s.patch:
            event = "mismatch"
    if event in _FAILURES:
        return replace(s, phase="done", cause=event, verdict=_FAILURES[event])
    if s.phase == "mutant":
        # A mutant on a weaker backend than the primary proves nothing about the oracle.
        seen = "weaker" if s.strong and value != "strong" else event
        refused = seen != "proven"
        held = s.held + (not refused)
        phase = "judge" if refused or held == s.mutants else "mutant"
        return replace(s, phase=phase, mutant=seen, refused=refused, held=held)
    passed = s.passed + _BITS[s.phase]
    if s.phase == "primary":
        phase = "mutant" if event == "zero" and s.mutants else "judge"
        return replace(s, phase=phase, passed=passed, primary=event, strong=value == "strong")
    if s.phase == "judge":
        s = replace(s, phase="done", passed=passed, cause="ok", verdict=_verdict(s))
        return replace(s, evidence=_evidence(s))
    return replace(s, phase=_NEXT[s.phase], passed=passed)


@dataclass(frozen=True)
class Run:
    docker: bool
    todo: str = "spawn"  # the step to do next; "return" and "raise" are the two ends
    cut: bool = False
    cause: str = ""  # why waiting ended: exit, deadline or raised
    fault: bool = False  # an exception was seen; it goes on after the cleanup
    code: str = ""  # zero, nonzero or unknown
    outcome: str = ""  # what the result may say: zero or nonzero


_RUN_EVENTS = {
    "spawn": ("spawned", "raised"),
    "wait": ("cut", "exit", "deadline", "raised"),
    "signal": ("signalled", "raised"),
    "reap": ("reaped", "raised"),
    "remove": ("removed", "kept", "raised"),
}


def exit_class(returncode: int, *, docker: bool) -> str:
    """Docker answers 125 when the run did not start or its outcome is not known."""
    if docker and (returncode < 0 or returncode == 125):
        return "unknown"
    return "nonzero" if returncode else "zero"


def _finish(s: Run) -> Run:
    if s.fault or (s.code == "unknown" and s.cause != "deadline"):
        return replace(s, todo="raise")
    outcome = "zero" if s.code == "zero" and not s.cut else "nonzero"
    return replace(s, todo="return", outcome=outcome)


def _clean_up(s: Run) -> Run:
    # A client that reported the exit code has removed its container because of --rm.
    if s.docker and (s.fault or s.cause == "deadline" or s.code == "unknown"):
        return replace(s, todo="remove")
    return _finish(s)


def execution_step(s: Run, event: str, value: str = "") -> Run:
    """``value`` is the class of the exit code for ``reaped``."""
    codes = ("zero", "nonzero", "unknown")[: 3 if s.docker else 2]
    if (
        event not in _RUN_EVENTS.get(s.todo, ())
        or (event == "cut" and s.cut)
        or (value not in codes if event == "reaped" else value)
    ):
        raise ValueError(f"unexpected {event} {value} in {s.todo}")
    if event == "cut":
        return replace(s, cut=True)
    if event == "raised":
        if s.todo in ("signal", "reap", "remove") and not s.fault:
            # An interrupt may have come before the step did anything: try it once more.
            return replace(s, fault=True)
        s = replace(s, fault=True)
        if s.todo == "wait":
            return replace(s, todo="signal", cause=event)
        if s.todo == "signal":
            return replace(s, todo="reap")
        if s.todo == "reap":
            return _clean_up(replace(s, code="unknown"))
        return replace(s, todo="raise")
    if s.todo == "spawn":
        return replace(s, todo="wait")
    if s.todo == "wait":
        return replace(s, todo="signal", cause=event)
    if s.todo == "signal":
        return replace(s, todo="reap")
    if s.todo == "reap":
        return _clean_up(replace(s, code=value))
    return _finish(s) if event == "removed" else replace(s, todo="raise")
