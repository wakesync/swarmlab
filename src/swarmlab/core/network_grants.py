"""One TAP state. Host serializes transitions and reserves grant IDs globally."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Identity:
    tap: str
    host: str
    guest: str
    mac: str


def identity(index: int) -> Identity:
    if not 0 <= index < 16384:
        raise ValueError(index)
    x, y = divmod(4 * index, 256)
    return Identity(
        f"tap-sb-{index}",
        f"10.200.{x}.{y + 1}",
        f"10.200.{x}.{y + 2}",
        f"06:00:0a:c8:{x:02x}:{y + 2:02x}",
    )


@dataclass(frozen=True)
class Slot:
    phase: str = "free"
    generation: int = 0
    previous: int = -1
    now: float = 0
    release: float = -60
    grant: str = "minted"
    rules: bool = False
    owners: int = 0
    uses: int = 0
    allowed: bool = False
    lookup: int = 0
    event: str = "idle"
    expires: int = 120
    sandbox: str = ""
    token: str = ""

    def advance(self, now: float) -> Slot:
        if now < self.now:
            raise ValueError("clock rollback")
        s = replace(self, now=now, event="idle", allowed=False)
        if now >= self.expires and self.grant in ("minted", "bound"):
            return replace(s, grant="expired", owners=0)
        return s

    def bind(self, sandbox: str, token: str, expires: int) -> Slot:
        if self.phase != "free" or self.now < self.release + 60 or expires <= self.now:
            raise ValueError("unavailable")
        return replace(
            self,
            phase="installing_rules",
            generation=self.next_generation(),
            previous=self.generation,
            grant="bound",
            owners=1,
            uses=0,
            sandbox=sandbox,
            token=token,
            expires=expires,
        )

    def live(self, generation: int) -> bool:
        return (
            self.phase == "active"
            and self.rules
            and self.generation == generation
            and self.grant == "bound"
            and self.now < self.expires
        )

    def quarantine(self) -> Slot:
        return replace(
            self,
            phase="quarantined",
            release=self.now,
            rules=False,
            owners=0,
            grant="revoked" if self.grant == "bound" else self.grant,
            allowed=False,
        )

    def next_generation(self) -> int:
        return self.generation + 1

    def reusable(self) -> bool:
        return self.now >= self.release + 60

    def install_phase(self, success: bool) -> str:
        return "active" if success else "quarantined"

    def apply(self, op: str) -> Slot:
        s = self.advance(self.now)
        busy = s.phase in ("active", "revoking", "installing_rules")
        match op:
            case "idle":
                return s
            case "restart":
                return replace(s.quarantine() if busy else s, event="restart")
            case "free" if s.phase == "quarantined" and s.reusable():
                return replace(s, phase="free")
            case "fail" if s.phase == "installing_rules":
                return replace(s.quarantine(), phase=s.install_phase(False), event="failed")
            case "install" if s.phase == "installing_rules" and s.grant == "bound":
                return replace(s, phase=s.install_phase(True), rules=True)
            case "stop" if s.phase == "active":
                return replace(s, phase="revoking")
            case "release" if s.phase == "revoking":
                return s.quarantine()
            case "revoke" if s.grant == "bound":
                return replace(s, grant="revoked", owners=0)
            case "consume" if s.live(s.generation):
                return replace(s, grant="consumed", owners=0, uses=s.uses + 1)
            case "check" | "stale" if s.phase == "active":
                g = s.generation - int(op == "stale")
                return replace(s, lookup=g, allowed=s.live(g))
            case _:
                raise ValueError(op)


@dataclass(frozen=True)
class State:
    a: Slot = Slot()
    b: Slot = Slot()
    x: int = 0
    y: int = 0
    cx: int = 0
    cy: int = 0
    allocA: int = 0
    allocB: int = 0
    event: str = "idle"
    actor: str = ""
    lookup: int = 0
    allowed: bool = False

    def tap(self, i: str) -> Slot:
        return self.a if i == "a" else self.b

    def update(self, i: str, t: Slot) -> State:
        # Observations belong to the current edge, not to the persistent TAP.
        t = replace(t, event="idle", allowed=False, lookup=0)
        return replace(self, a=t) if i == "a" else replace(self, b=t)


Action = tuple[str, str]


class Lifecycle:
    def initial(self) -> State:
        return State()

    def actions(self, state: State) -> Iterable[Action]:
        yield "", "idle"
        yield "", "restart"
        if state.a.now < 120:
            yield "", "tick"
        for i in ("a", "b"):
            for op in (
                "x",
                "y",
                "free",
                "fail",
                "install",
                "stop",
                "release",
                "revoke",
                "consume",
                "check",
                "stale",
            ):
                try:
                    self.step(state, (i, op))
                except ValueError:
                    continue
                yield i, op

    def step(self, state: State, action: Action) -> State:
        i, op = action
        z = replace(state, event="idle", actor="", lookup=0, allowed=False)
        if op == "idle":
            return z
        if op == "restart":
            actor = next((k for k in ("a", "b") if z.tap(k).phase == "active"), "")
            return replace(
                z.update("a", z.a.apply(op)).update("b", z.b.apply(op)), event=op, actor=actor
            )
        if op == "tick" and z.a.now < 120:
            n = z.a.now + 60
            return replace(z, a=z.a.advance(n), b=z.b.advance(n))
        t = z.tap(i)
        if op in ("x", "y"):
            bound = t.bind(i, op, 120)
            other = z.b if i == "a" else z.a
            if self.reserved(z, op):
                if other.token == op and other.grant == "bound":
                    return replace(z, event="duplicate", actor=i)
                raise ValueError("spent")
            z = replace(
                z,
                allocA=z.allocA + int(i == "a"),
                allocB=z.allocB + int(i == "b"),
                x=z.x + int(op == "x"),
                y=z.y + int(op == "y"),
            )
            return z.update(i, bound)
        result = t.apply(op)
        if op == "consume":
            z = replace(z, cx=z.cx + int(t.token == "x"), cy=z.cy + int(t.token == "y"))
        if op in ("check", "stale", "fail"):
            z = replace(
                z, actor=i, allowed=result.allowed, lookup=result.lookup, event=result.event
            )
        return z.update(i, result)

    def reserved(self, z: State, token: str) -> bool:
        return bool(z.x if token == "x" else z.y)

    def project(self, state: State) -> dict[str, object]:
        data = asdict(state)
        data["now"] = state.a.now
        for i in ("a", "b"):
            data[i] = {
                k: data[i][k] for k in ("phase", "generation", "release", "grant", "rules", "token")
            }
        return {"s": data}
