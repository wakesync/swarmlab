"""Ledger decisions of the snapshot store: quota, pins, publication, removal and sweep.

Pure: the store keeps files, devices, locks and saves, and asks here inside one ledger
transaction. A refusal changes nothing. Ancestry must be finite, which the store checks on load.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal


class Tier(StrEnum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


@dataclass(frozen=True)
class Row:
    tenant: str
    attempt: str
    tier: str
    digest: str
    parent: str
    charge: int
    touched: int
    mappings: int = 0
    leases: frozenset[str] = frozenset()
    staging: bool = False
    moving: bool = False
    deleting: bool = False
    fenced: bool = False
    cache_owner: str = ""


type Ledger = Mapping[str, Row]
type Lease = tuple[str, str]


@dataclass(frozen=True)
class Refusal:
    kind: Literal["pinned", "integrity", "quota", "missing"]
    text: str


@dataclass(frozen=True)
class Quota:
    capacity: int
    attempt: int
    tenant: int
    scratch: int


@dataclass(frozen=True)
class Room:
    """A tier's measured device, and the device of every available tier."""

    free: int
    total: int
    device: int
    devices: Mapping[Tier, int]


@dataclass(frozen=True)
class Undo:
    """Delete the files first: every tier, or only the tier that was being written."""

    rows: Ledger
    everywhere: bool


def pins(rows: Ledger, k: str) -> int:
    return rows[k].mappings + sum(row.parent == k for row in rows.values())


def mapped(rows: Ledger, k: str, *, ignore: Lease | None = None) -> bool:
    """Is this generation or a descendant leased, apart from the caller's own lease?"""
    if k not in rows:
        raise KeyError(k)
    for key, row in rows.items():
        own = ignore is not None and ignore[0] == key and ignore[1] in row.leases
        if row.mappings - own <= 0:
            continue
        ancestor = key
        while ancestor != k and rows[ancestor].parent:
            ancestor = rows[ancestor].parent
        if ancestor == k:
            return True
    return False


def admit(rows: Ledger, k: str, new: Row, base: str, release: Lease | None) -> Refusal | None:
    """May this generation be created, or moved to L2 if it exists?"""
    current = rows.get(k)
    if current is None:
        if new.tier == Tier.L2:
            return Refusal("integrity", "demotion source disappeared")
    elif (
        current.moving
        or current.deleting
        or current.fenced
        or current.tier != Tier.L1
        or new.tier != Tier.L2
        or current.digest != new.digest
        or mapped(rows, k, ignore=release)
    ):
        return Refusal("pinned", k)
    if not new.parent:
        return None
    if new.parent not in rows:
        return Refusal("missing", new.parent)
    ancestor = rows[new.parent]
    usable = ancestor.digest == base
    while usable:
        usable = not (ancestor.fenced or ancestor.deleting or ancestor.staging)
        if not ancestor.parent:
            break
        ancestor = rows[ancestor.parent]
    return None if usable else Refusal("integrity", "parent unavailable")


def within_quota(rows: Ledger, tenant: str, attempt: str, size: int, quota: Quota) -> bool:
    owned = [row for row in rows.values() if row.tenant == tenant]
    used = sum(row.charge for row in owned if row.attempt == attempt)
    return sum(row.charge for row in owned) + size <= quota.tenant and (
        not attempt or used + size <= quota.attempt
    )


def evictable(rows: Ledger, tenant: str, protect: str) -> list[str]:
    """Idle L3 bases in eviction order: the tenant's own first, then the oldest."""
    pinned = {row.parent for row in rows.values()} | {k for k, row in rows.items() if row.mappings}
    idle = [
        (row.cache_owner != tenant, row.touched, k)
        for k, row in rows.items()
        if row.tier == Tier.L3
        and k not in pinned
        and not (row.fenced or row.staging or row.deleting)
        and k != protect
    ]
    return [k for _, _, k in sorted(idle)]


def make_room(
    rows: Ledger, size: int, room: Room, quota: Quota, idle: Sequence[str], *, move: bool
) -> str | Refusal:
    """Empty if the size fits now, else the next base to evict. Evict only if that can help."""
    pending = sum(
        row.charge
        for row in rows.values()
        if (row.staging or row.moving)
        and room.devices[Tier.L2 if row.moving else Tier(row.tier)] == room.device
    )
    needed = size + pending + quota.scratch + min(quota.capacity, room.total) // 5
    total = sum(row.charge * (1 + row.moving) for row in rows.values()) + size
    limit = quota.capacity * 4 // 5 - quota.scratch
    if not move:
        limit = min(limit, 7 * quota.capacity // 10)
    short = room.free < needed
    if not short and total <= limit:
        return ""
    gain = sum(rows[k].charge for k in idle)
    helps = room.devices[Tier.L3] == room.device and room.free + gain >= needed
    if not idle or (short and not helps) or total - gain > limit:
        return Refusal("quota", "host or filesystem reserve")
    return idle[0]


def reserve(rows: Ledger, k: str, new: Row, release: Lease | None) -> Ledger:
    """Record an admitted write. The caller's lease ends in the same save."""
    after = dict(rows)
    if release is not None and release[0] in after and release[1] in after[release[0]].leases:
        held = after[release[0]]
        after[release[0]] = replace(
            held, mappings=held.mappings - 1, leases=held.leases - {release[1]}
        )
    after[k] = replace(after[k], moving=True) if k in after else replace(new, staging=True)
    return after


def publish(rows: Ledger, k: str, new: Row) -> Ledger | Refusal:
    """Make renamed files the generation, unless its base or a reader changed meanwhile."""
    if k not in rows:
        return Refusal("missing", k)
    after = dict(rows)
    current = rows[k]
    if current.parent:
        base = rows[current.parent]
        if base.fenced or base.deleting:
            return Refusal("integrity", "parent fenced")
        owner = new.tenant if base.tier == Tier.L3 else base.cache_owner
        after[current.parent] = replace(base, touched=new.touched, cache_owner=owner)
    if new.tier == Tier.L2:
        if current.fenced or not current.moving:
            return Refusal("integrity", "move invalidated")
        if mapped(rows, k):
            return Refusal("pinned", k)
    after[k] = replace(current, tier=new.tier, staging=False, moving=False)
    return after


def undo(rows: Ledger, k: str, tier: str) -> Undo | None:
    """Settle a failed write. None keeps a generation that is already published."""
    current = rows.get(k)
    if current is None:
        return None
    if current.moving and not current.staging:
        return Undo({**rows, k: replace(current, moving=False)}, everywhere=False)
    if current.staging:
        return Undo(forget(rows, k), everywhere=False)
    # Published but still fenced: no teardown was requested, so nobody needs it.
    if current.fenced and tier == Tier.L1 and not pins(rows, k):
        return Undo(forget(rows, k), everywhere=True)
    return None


def condemn(rows: Ledger, k: str, *, attested: bool) -> Ledger | Refusal:
    """Mark before deleting any file, so that a restart finishes the removal."""
    if k not in rows:
        return Refusal("missing", k)
    row = rows[k]
    if pins(rows, k) or row.staging or row.moving or (row.fenced and not attested):
        return Refusal("pinned", k)
    return {**rows, k: replace(row, deleting=True)}


def forget(rows: Ledger, k: str) -> Ledger:
    return {key: row for key, row in rows.items() if key != k}


def orphaned(rows: Ledger, tier: str, name: str) -> bool | Refusal:
    """Is this directory left over from an interrupted write, move or removal?"""
    if name in rows and rows[name].tier == tier:
        return False
    if not re.fullmatch("(?:stage-)?[a-f0-9]{64}", name):
        return Refusal("integrity", "unexpected artifact")
    return True
