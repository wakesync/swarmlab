"""Fixed RLVR lifecycle. Reserving both slots permits exactly one work owner.

One Session is one reservation. Its slots are logical ownership, not pool bookings: NodePool
alone picks daemons and limits how many reservations share them, and env_server counts
max_envs. A handoff on a stopping server sets the slots to zero before the pool bookings are
released. Until that cleanup ends, only the entry in env_server's registry keeps the
reservation, and the server counts as drained only when the registry is empty.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Session:
    status: str = "serving"
    owner: int = 0
    phase: str = "idle"
    closing: bool = False
    slots: tuple[int, int] = (0, 0)
    witness: int = 0


class Lifecycle:
    def initial(self) -> Session:
        return Session()

    def actions(self, state: Session) -> Iterable[tuple[str, int]]:
        yield "idle", 0
        serving = state.status == "serving"
        n = state.owner
        if serving:
            yield "stop", 0
            if not n:
                for node in (1, 2):
                    yield "reset", node
                    yield "fast", node
        elif state.status == "stopping" and not n:
            yield "stopped", 0
        if state.phase in ("creating", "created"):
            yield "fail", n
            yield ("create" if state.phase == "creating" else "handoff"), n
        elif n:
            if not state.closing:
                yield "close", n
                if state.phase == "active":
                    yield "score", n
            elif state.phase != "scoring":
                yield "drain", n
            if state.phase == "scoring":
                yield "finish", n

    def step(self, state: Session, action: tuple[str, int]) -> Session:
        if action not in self.actions(state):
            raise ValueError("disabled action")
        op, n = action
        match op:
            case "idle":
                return state
            case "stop":
                return replace(
                    state, status="stopping", closing=state.phase in ("active", "scoring", "scored")
                )
            case "stopped":
                return replace(state, status="stopped")
            case "reset" | "fast":
                return Session(
                    owner=n,
                    phase="creating" if op == "reset" else "active",
                    slots=(1, 1),
                    witness=3 - n,
                )
            case "create":
                return replace(state, phase="created")
            case "handoff" if state.status == "serving":
                return replace(state, phase="active")
            case "handoff" | "fail" | "drain":
                return Session(status=state.status)
            case "close":
                return replace(state, closing=True)
            case "score":
                return replace(state, phase="scoring")
            case "finish":
                return replace(state, phase="scored", witness=0, slots=(1, 0) if n == 1 else (0, 1))
            case _:
                raise ValueError(op)

    def project(self, state: Session) -> dict[str, object]:
        return {
            "s": {
                "status": state.status,
                "registryOwner": 0,
                "closing": {"#set": [state.owner] if state.closing else []},
                "slots": {"#map": list(map(list, enumerate(state.slots, 1)))},
                "env": {
                    "#map": [
                        [
                            n,
                            {
                                "phase": state.phase if n == state.owner else "idle",
                                "witness": state.witness if n == state.owner else 0,
                            },
                        ]
                        for n in (1, 2)
                    ]
                },
            }
        }
