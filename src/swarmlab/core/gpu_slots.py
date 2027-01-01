"""Pure admission decisions for a validated, index-ordered GPU inventory.

A group is the complete ordered set of indices in one lease. The caller must
first authenticate the lease by object identity: groups can be reused.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

type Group = tuple[int, ...]


@dataclass(frozen=True)
class Slots:
    inventory: tuple[tuple[int, int], ...]  # (index, MiB)
    groups: frozenset[Group] = frozenset()
    quarantine: tuple[tuple[int, str], ...] = ()

    @property
    def active(self) -> set[int]:
        return {i for group in self.groups for i in group}

    def free(self, minimum: int) -> Group:
        busy = self.active.union(dict(self.quarantine))
        return tuple(i for i, mib in self.inventory if mib >= minimum and i not in busy)

    def reserve(self, count: int, minimum: int) -> tuple[Slots, Group]:
        group = self.free(minimum)[:count]
        if not group or len(group) != count:
            return self, ()
        return replace(self, groups=self.groups.union((group,))), group

    def release(self, group: Group, dirty: bool, reason: str | None) -> Slots:
        if group not in self.groups:
            raise ValueError("unknown, forged or released GPU lease")
        faults = dict(self.quarantine)
        if dirty:
            faults.update(dict.fromkeys(group, reason or "unclean release"))
        return replace(
            self, groups=self.groups.difference((group,)), quarantine=tuple(faults.items())
        )

    def mark(self, index: int, reason: str) -> Slots:
        if index not in dict(self.inventory):
            raise ValueError("unknown GPU")
        faults = dict(self.quarantine)
        faults[index] = reason.strip()
        return replace(self, quarantine=tuple(faults.items()))

    def clear(self, index: int) -> Slots:
        if index not in dict(self.inventory) or index in self.active:
            raise ValueError("unknown or leased GPU")
        faults = dict(self.quarantine)
        faults.pop(index, None)
        return replace(self, quarantine=tuple(faults.items()))
