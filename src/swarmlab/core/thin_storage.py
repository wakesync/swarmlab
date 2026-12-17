"""Immutable intent reducer. The shell supplies pressure and observed unmap success."""

from collections.abc import Iterable
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Device:
    id: int
    parent: int = 0
    owner: str = ""
    phase: str = "creating"
    mapped: bool = False
    mounted: bool = False
    refs: int = 0


@dataclass(frozen=True)
class State:
    next_id: int = 1
    devices: tuple[Device, ...] = ()

    def get(self, i: int) -> Device:
        if type(i) is not int:
            raise ValueError("invalid device ID")
        for d in self.devices:
            if d.id == i:
                return d
        raise KeyError(i)

    def update(self, d: Device) -> "State":
        return replace(self, devices=tuple(d if old.id == d.id else old for old in self.devices))

    def recovery(self) -> tuple[int, ...]:
        return tuple(d.id for d in self.devices if d.parent or d.phase != "ready")


RETIRING = ("tearing_down", "quarantined", "deleting")


class ThinPressure(ValueError):
    """Watermark prevents allocation."""


class ThinUnavailable(ValueError):
    """Storage unavailable or IDs exhausted."""


def advance(s: State, op: str, i: int = 0, owner: str = "", high: bool = False) -> State:
    if (
        type(i) is not int
        or type(s.next_id) is not int
        or any(type(v) is not int for d in s.devices for v in (d.id, d.parent, d.refs))
    ):
        raise ValueError("invalid integer metadata")
    if op in ("base", "snap"):
        if high:
            raise ThinPressure("allocation denied")
        if not 1 <= s.next_id < 2**24 or any(d.id >= s.next_id for d in s.devices):
            raise ThinUnavailable("allocation denied")
        if op == "snap":
            base = s.get(i)
            if base.phase != "ready" or not owner or any(d.owner == owner for d in s.devices):
                raise ValueError("invalid binding")
            s = s.update(replace(base, refs=base.refs + 1))
        elif i or owner:
            raise ValueError("invalid base")
        return State(s.next_id + 1, (*s.devices, Device(s.next_id, i, owner)))
    d = s.get(i)
    match op:
        case "map" if d.phase == "creating" and not d.mapped:
            new = replace(d, mapped=True)
        case "finish" if d.phase == "creating" and d.mapped == bool(d.parent):
            new = replace(d, phase="active" if d.parent else "ready")
        case "mount" if d.phase == "active" and not d.mounted:
            new = replace(d, mounted=True)
        case "unmount" if d.mounted:
            new = replace(d, mounted=False)
        case "teardown" if not d.refs and d.phase not in RETIRING:
            new = replace(d, phase="tearing_down" if d.parent else "deleting")
        case "busy" if d.phase == "tearing_down" and d.mapped:
            new = replace(d, phase="quarantined")
        case "unmap" if d.mapped and not d.mounted and (not d.parent or d.phase in RETIRING):
            new = replace(d, mapped=False)
        case "delete" if d.phase in RETIRING and not (d.mapped or d.mounted or d.refs):
            if d.parent:
                base = s.get(d.parent)
                s = s.update(replace(base, refs=base.refs - 1))
            return replace(s, devices=tuple(x for x in s.devices if x.id != i))
        case _:
            raise ValueError("disabled " + op)
    return s.update(new)


@dataclass(frozen=True)
class Model:
    pool: State = State()
    high: bool = False
    event: str = ""
    recovering: bool = False


type Action = tuple[str, int, str]


class Lifecycle:
    """Bound import to one base, abstract its temporary mapping inside creation."""

    def initial(self) -> Model:
        return Model()

    def actions(self, state: Model) -> Iterable[Action]:
        yield "pressure", 0, ""
        s = state.pool
        if state.high:
            yield "reject", 0, ""
        elif s.next_id == 1:
            yield "base", 0, ""
        elif s.next_id <= 3 and s.devices and s.get(1).phase == "ready":
            for g in ("a", "b"):
                if all(d.owner != g for d in s.devices):
                    yield "snap", 1, g
        if any(d.parent for d in s.devices):
            yield "restart", 0, ""
        for d in s.devices:
            for op in ("finish", "teardown", "delete", "map", "mount", "unmount", "busy", "unmap"):
                if not d.parent and op == "map":
                    continue
                try:
                    advance(s, op, d.id)
                except ValueError:
                    continue
                yield op, d.id, ""

    def step(self, state: Model, action: Action) -> Model:
        op, i, g = action
        s = state.pool
        if op == "pressure":
            return Model(s, not state.high, recovering=state.recovering)
        if op == "reject":
            return Model(s, True, "rejected", state.recovering)
        if op == "restart":
            for d in s.devices:
                if d.parent and d.phase not in RETIRING:
                    s = advance(s, "teardown", d.id)
            return Model(s, state.high, "restart", True)
        event = "allocated" if op in ("base", "snap") else ""
        if op == "delete" and s.get(i).phase == "quarantined":
            event = "cleared"
        if op == "delete" and state.recovering and s.get(i).parent and s.get(1).refs == 1:
            event = "reconciled"
        return Model(
            advance(s, op, i, g, state.high),
            state.high,
            event,
            state.recovering and event != "reconciled",
        )

    def project(self, state: Model) -> dict[str, object]:
        by_id = {d.id: d for d in state.pool.devices}
        base = by_id.get(1, Device(1, phase="absent"))
        disks: list[list[object]] = []
        for i in (2, 3):
            d = by_id.get(i, Device(i, phase="absent"))
            disks.append(
                [i, dict(phase=d.phase, owner=d.owner, mapped=d.mapped, mounted=d.mounted)]
            )
        return {
            "s": dict(
                base=base.phase,
                refs=base.refs,
                disks={"#map": disks},
                cursor=state.pool.next_id,
                high=state.high,
                event=state.event,
                recovering=state.recovering,
                deletedBusy=False,
            )
        }
