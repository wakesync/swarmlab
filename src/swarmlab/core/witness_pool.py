"""Pin ownership transitions. The caller serializes changes and supplies sweep evidence."""

from collections.abc import Iterable
from dataclasses import dataclass, replace


def accepts_shape(pinned: bool, vcpus: int) -> bool:
    return not pinned or vcpus == 1


def has_slot(slots: int, active: int, local: int, available: int | None) -> bool:
    ceiling = slots if available is None else min(slots, active + available)
    return max(active, local) < ceiling


@dataclass(frozen=True)
class Pool:
    pins: tuple[int, ...]
    boot: frozenset[int] = frozenset()
    live: frozenset[int] = frozenset()
    quarantine: frozenset[int] = frozenset()
    event: str = "init"

    @property
    def busy(self) -> frozenset[int]:
        return self.boot | self.live

    @property
    def free(self) -> frozenset[int]:
        return frozenset(self.pins) - self.busy - self.quarantine

    def reserve(self, cpu: int, vcpus: int) -> "Pool":
        if (
            cpu not in self.free
            or not accepts_shape(True, vcpus)
            or not has_slot(len(self.pins), len(self.busy), 0, len(self.free))
        ):
            raise ValueError("invalid pin reservation")
        return replace(self, boot=self.boot | {cpu}, event="reserve")

    def activate(self, cpu: int) -> "Pool":
        if cpu not in self.boot:
            raise ValueError("pin not reserved")
        return replace(self, boot=self.boot - {cpu}, live=self.live | {cpu}, event="activate")

    def release(self, cpu: int, *, clean: bool, timeout: bool = False) -> "Pool":
        if cpu not in self.busy:
            raise ValueError("pin already released")
        event = (
            ("bootFailNoVm" if clean else "bootFailVm")
            if cpu in self.boot
            else (("timeout" if timeout else "close") if clean else "dirty")
        )
        return replace(
            self,
            boot=self.boot - {cpu},
            live=self.live - {cpu},
            quarantine=self.quarantine if clean else self.quarantine | {cpu},
            event=event,
        )

    def sweep(self, cpu: int, *, empty: bool) -> "Pool":
        if not empty or cpu not in self.quarantine:
            return self
        return replace(self, quarantine=self.quarantine - {cpu}, event="sweep")

    def health(self, cores: list[list[int]], slots: int, available: int) -> dict[str, object]:
        return {
            "verify_pins": [
                {
                    "cpu": c[0],
                    "idle_siblings": c[1:],
                    "busy": c[0] in self.busy,
                    "quarantined": c[0] in self.quarantine,
                }
                for c in cores
            ],
            "active_verify_pins": sorted(self.busy),
            "quarantined_verify_pins": sorted(self.quarantine),
            "verify_slots": len(self.pins) or slots,
            "available_verify_slots": min(available, len(self.free)) if self.pins else available,
        }


class Lifecycle:
    def initial(self) -> Pool:
        return Pool((1, 2))

    def actions(self, state: Pool) -> Iterable[tuple[str, int]]:
        yield "idle", 0
        for cpu in state.pins:
            for op in (
                "reserve",
                "wrong",
                "activate",
                "bootFailNoVm",
                "bootFailVm",
                "close",
                "timeout",
                "dirty",
                "sweep",
            ):
                try:
                    self.step(state, (op, cpu))
                except ValueError:
                    continue
                yield op, cpu

    def step(self, state: Pool, action: tuple[str, int]) -> Pool:
        op, p = action
        if op == "idle":
            return state
        if op in ("reserve", "wrong"):
            return state.reserve(p, 1 if op == "reserve" else 2)
        if op == "activate":
            return state.activate(p)
        if op == "sweep" and p in state.quarantine:
            return state.sweep(p, empty=True)
        if (op in ("bootFailNoVm", "bootFailVm") and p in state.boot) or (
            op in ("close", "timeout", "dirty") and p in state.live
        ):
            return state.release(
                p, clean=op not in ("bootFailVm", "dirty"), timeout=op == "timeout"
            )
        raise ValueError(op)

    def project(self, state: Pool) -> dict[str, object]:
        return {
            "s": {
                "free": {"#set": sorted(state.free)},
                "boot": {"#set": sorted(state.boot)},
                "live": {"#set": sorted(state.live)},
                "quarantine": {"#set": sorted(state.quarantine)},
                "unsafe": {"#set": sorted(state.quarantine)},
                "debt": len(state.busy),
                "shape": 1,
                "available": len(state.free),
                "event": state.event,
            }
        }
