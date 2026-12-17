"""One gateway slot. The host serializes events and owns credential identity."""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from swarmlab.core.itf import Snapshot


@dataclass(frozen=True)
class Slot:
    generation: int = 0
    phase: str = "free"
    pins: int = 0
    pinned: int = 0
    writer: int = 0
    stopped: bool = False
    keys: frozenset[str] = frozenset()
    charges: int = 0


def transition(s: Slot, event: str, generation: int, *, limit: int, key: str = "") -> Slot:
    """Rejected or duplicate operations stutter. Closing permits only existing pins."""
    if generation != s.generation:
        return s
    if event == "acquire" and s.phase == "free" and not s.stopped:
        return Slot(generation=generation + 1, phase="open")
    if event == "pin" and s.phase == "open" and s.pins < limit:
        return replace(s, pins=s.pins + 1, pinned=generation)
    if event == "charge" and s.pins and key and key not in s.keys:
        return replace(s, writer=generation, keys=s.keys | {key}, charges=s.charges + 1)
    if event == "finish" and s.pins:
        last = s.pins == 1
        return replace(
            s,
            pins=s.pins - 1,
            pinned=0 if last else generation,
            phase="free" if last and s.phase == "closing" else s.phase,
        )
    if event == "stop" or (event == "release" and s.phase == "open"):
        return replace(
            s,
            phase="closing" if s.pins else "free",
            stopped=s.stopped or event == "stop",
            writer=generation,
        )
    return s


type Event = tuple[str, int, str]


class Lifecycle:
    """Finite instance: two assignments, two pins and two turn keys."""

    def initial(self) -> Slot:
        return Slot()

    def actions(self, state: Slot) -> Iterable[Event]:
        if state.generation < 2:
            yield ("acquire", state.generation, "")
        yield ("stop", state.generation, "")
        for g in range(1, 3):
            for op in ("pin", "finish", "release"):
                yield (op, g, "")
            for key in ("a", "b"):
                yield ("charge", g, key)

    def step(self, state: Slot, action: Event) -> Slot:
        op, g, key = action
        return transition(state, op, g, limit=2, key=key)

    def project(self, state: Slot) -> Snapshot:
        return {
            "s": dict(
                generation=state.generation,
                phase=state.phase,
                pins=state.pins,
                pinned=state.pinned,
                writer=state.writer,
                stopped=state.stopped,
                a="a" in state.keys,
                b="b" in state.keys,
                charges=state.charges,
            )
        }
