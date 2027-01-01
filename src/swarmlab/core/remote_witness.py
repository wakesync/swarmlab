"""Transitions of one remote witness replay, used by verify_with_remote_witness.

harness.live_agent reports each observation as an event and checks the returned
phase before the primary, a failover, every hostile command and a PASS. Level and
eligible bound the evidence. Retry conditions, the deadline, signature checks,
verdicts and texts stay there, and so does the cap for a witness on the session
host: it is applied after the exchange, so level and eligible can be higher than
the receipt. cluster.worker_daemon does not use this reducer.

Start after static admission with required set to the number of hostile commands.
Health summarizes reservation identity, key and jail checks. Busy means retryable
transport with budget and a retry callback. It may repeat: the caller's deadline
and its supply of witnesses bound failover, so nothing here promises termination.
Expired is losing that budget during spare health. Debug is the same-node override:
it caps only the witness it describes, and a spare is judged anew. Transport is any
other worker error; failed is a replay without a usable result, in health a
malformed reply. Cancel yields no receipt. Identity includes base, patch,
environment and command. Signature covers both Ed25519 checks; unsigned is optional
mode only, with consistent signing on subsequent calls.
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
            extra = ("expired",) if state.spare else ()
            return ("ready", "debug", "changed", "busy", "cancel", "transport", "failed", *extra)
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
    common = ("ok", "mirror", "signature", "identity", "replay", "weak", "transport", "cancel")
    return (*common, *extra)


def advance(state: Replay, event: str) -> Replay:
    if event not in actions(state):
        raise ValueError(event)
    if event == "stop":
        return state
    result = replace(state, event=event, phase="done")
    if state.phase == "receipt":
        return replace(result, eligible=event == "trusted" and state.level == 2)
    if event == "busy":
        return replace(result, phase="health", spare=True)
    if event in ("ready", "debug"):
        return replace(result, phase="primary", independent=event != "debug")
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


@dataclass(frozen=True)
class Lifecycle:
    required: int = 2

    def initial(self) -> Replay:
        return Replay(required=self.required)

    def actions(self, state: Replay) -> tuple[str, ...]:
        return actions(state)

    def step(self, state: Replay, action: str) -> Replay:
        return advance(state, action)

    def project(self, state: Replay) -> dict[str, object]:
        return {"s": asdict(state)}
