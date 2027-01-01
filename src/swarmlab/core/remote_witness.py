"""Bounded reference for remote FP2 replay, not a production integration.

Neither harness.live_agent nor cluster.worker_daemon consumes this reducer.
Start after static admission. Health summarizes reservation identity, key and
jail checks. Busy means retryable transport with budget and a retry callback;
expired includes losing the budget during spare health. Identity includes
base, patch, environment and command. Signature covers both Ed25519 checks;
unsigned is optional mode only, with consistent signing on subsequent calls.
Mirror compares each staged tree to the problem pin. WrongParent includes
hostile set or parent nonce mismatch. Serial numbers abstract distinct accepted
requests, not entropy or a persistent nonce cache. Receipt trust is evaluated
separately at the signed VERIFIED_ORACLE floor. No cryptography or VM is run.
"""

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Replay:
    phase: str = "health"
    event: str = ""
    spare: bool = False
    required: int = 2
    held: int = 0
    nonce: int = 0
    parent: int = 0
    signed: bool = True
    independent: bool = True
    secure: bool = True
    level: int = 0
    eligible: bool = False


def actions(state: Replay) -> tuple[str, ...]:
    match state.phase:
        case "health":
            return ("ready", "changed", "busy", "cancel") + (
                ("expired",) if state.spare else ("debug", "bare")
            )
        case "receipt":
            return ("trusted", "tampered")
        case "done":
            return ("stop",)
        case "primary":
            extra = ("busy", "lateBusy", "unsigned", "failed")
        case "hostile":
            extra = ("wrongParent", "accepted", "inconclusive")
        case _:
            raise ValueError(state.phase)
    return ("ok", "mirror", "signature", "identity", "replay", "weak", "transport", *extra)


def advance(state: Replay, event: str) -> Replay:
    if event not in actions(state):
        raise ValueError(event)
    if event == "stop":
        return state
    result = replace(state, event=event, phase="done")
    if state.phase == "receipt":
        return replace(result, eligible=event == "trusted" and state.level == 2)
    if event == "busy" and not state.spare:
        return replace(result, phase="health", spare=True)
    if event in ("ready", "debug", "bare"):
        return replace(
            result,
            phase="primary",
            independent=state.independent and event != "debug",
            required=0 if event == "bare" else state.required,
        )
    if event not in ("ok", "weak", "unsigned"):
        return result
    if state.phase == "primary":
        result = replace(
            result, parent=state.nonce + 1, signed=event != "unsigned", secure=event != "weak"
        )
    elif event == "weak" and state.secure:
        return result
    else:
        result = replace(result, held=state.held + 1)
    result = replace(result, nonce=state.nonce + 1)
    if result.held < result.required:
        return replace(result, phase="hostile")
    oracle = result.signed and result.secure and result.independent and result.held > 0
    return replace(result, phase="receipt", level=2 if oracle else 1)


class Lifecycle:
    def initial(self) -> Replay:
        return Replay()

    def actions(self, state: Replay) -> tuple[str, ...]:
        return actions(state)

    def step(self, state: Replay, action: str) -> Replay:
        return advance(state, action)

    def project(self, state: Replay) -> dict[str, object]:
        return {"s": asdict(state)}
