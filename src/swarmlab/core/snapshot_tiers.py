"""Ledger decisions of the snapshot store: quota, pins, publication, removal and sweep.

Pure: the store keeps files, devices, locks and saves, and asks here inside one ledger
transaction. Rows are the store's own entries, read only. An answer names just the fields that
change, so values that a decision does not need are neither converted nor replaced. The store
checks on load that ancestry is finite and that every parent exists.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol, TypedDict


class Tier(StrEnum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class Row(Protocol):
    """What a decision may read. Loaded flags need not be booleans: only their truth counts."""

    @property
    def tenant(self) -> str: ...
    @property
    def attempt(self) -> str: ...
    @property
    def tier(self) -> str: ...
    @property
    def digest(self) -> str: ...
    @property
    def parent(self) -> str: ...
    @property
    def charge(self) -> int: ...
    @property
    def touched(self) -> int: ...
    @property
    def mappings(self) -> int: ...
    @property
    def leases(self) -> Collection[str]: ...
    @property
    def staging(self) -> bool: ...
    @property
    def moving(self) -> bool: ...
    @property
    def deleting(self) -> bool: ...
    @property
    def fenced(self) -> bool: ...
    @property
    def cache_owner(self) -> str: ...


class Change(TypedDict, total=False):
    """New field values, applied in order. ``ended`` is a lease token to delete."""

    ended: str
    mappings: int
    tier: str
    touched: int
    cache_owner: str
    staging: bool
    moving: bool
    deleting: bool


type Ledger = Mapping[str, Row]
type Lease = tuple[str, str]
# None deletes the row.
type Changes = Mapping[str, Change | None]


@dataclass(frozen=True)
class Refusal:
    kind: Literal["pinned", "integrity", "quota"]
    text: str


@dataclass(frozen=True)
class Quota:
    capacity: int
    attempt: int
    tenant: int
    scratch: int


@dataclass(frozen=True)
class Room:
    """What the store measured on the device that is written to."""

    free: int
    total: int
    # Do the L3 bases live there, so that evicting one frees space?
    bases: bool
    # Unfinished writes that end there and were promised space.
    waiting: Collection[str]


@dataclass(frozen=True)
class Undo:
    """Delete the files first: every tier, or only the tier that was being written."""

    changes: Changes
    everywhere: bool


def pins(rows: Ledger, k: str) -> int:
    return rows[k].mappings + sum(row.parent == k for row in rows.values())


def mapped(rows: Ledger, k: str, *, ignore: Lease | None = None) -> bool:
    """Is this generation or a descendant leased, apart from the caller's own lease?"""
    target = rows[k]
    for key, row in rows.items():
        count = row.mappings
        if ignore and ignore[0] == key and ignore[1] in row.leases:
            count -= 1
        if count <= 0:
            continue
        ancestor = row
        while ancestor is not target and ancestor.parent:
            ancestor = rows[ancestor.parent]
        if ancestor is target:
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
    ancestor = rows[new.parent]
    usable = ancestor.digest == base
    while usable:
        usable = not (ancestor.fenced or ancestor.deleting or ancestor.staging)
        if not usable or not ancestor.parent:
            break
        ancestor = rows[ancestor.parent]
    return None if usable else Refusal("integrity", "parent unavailable")


def within_quota(rows: Ledger, tenant: str, attempt: str, size: int, quota: Quota) -> bool:
    owned = [row for row in rows.values() if row.tenant == tenant]
    if sum(row.charge for row in owned) + size > quota.tenant:
        return False
    used = sum(row.charge for row in owned if row.attempt == attempt)
    return not attempt or used + size <= quota.attempt


def evictable(rows: Ledger, tenant: str, protect: str) -> list[str]:
    """Idle L3 bases in eviction order: the tenant's own first, then the oldest."""
    idle = [
        (row.cache_owner != tenant, row.touched, k)
        for k, row in rows.items()
        if row.tier == Tier.L3
        and not pins(rows, k)
        and not (row.fenced or row.staging or row.deleting)
        and k != protect
    ]
    return [k for _, _, k in sorted(idle)]


def destination(row: Row) -> Tier | None:
    """Where an unfinished write ends. None if the row is settled."""
    if row.staging or row.moving:
        return Tier.L2 if row.moving else Tier(row.tier)
    return None


def make_room(
    rows: Ledger, size: int, room: Room, quota: Quota, idle: Sequence[str], *, move: bool
) -> str | Refusal | None:
    """None if the size fits now, else the next base to evict. Evict only if that can help."""
    pending = sum(rows[k].charge for k in room.waiting)
    needed = size + pending + quota.scratch + min(quota.capacity, room.total) // 5
    # A loaded flag can be a number in a string, so it is converted here.
    total = sum(row.charge * (1 + int(row.moving)) for row in rows.values()) + size
    limit = quota.capacity * 4 // 5 - quota.scratch
    if not move:
        limit = min(limit, 7 * quota.capacity // 10)
    short = room.free < needed
    if not short and total <= limit:
        return None
    gain = sum(rows[k].charge for k in idle)
    helps = room.bases and room.free + gain >= needed
    if not idle or (short and not helps) or total - gain > limit:
        return Refusal("quota", "host or filesystem reserve")
    return idle[0]


def release(rows: Ledger, lease: Lease) -> Changes:
    """End one lease. A token that is already gone changes nothing."""
    k, token = lease
    if k not in rows or token not in rows[k].leases:
        return {}
    return {k: {"ended": token, "mappings": rows[k].mappings - 1}}


def reserve(k: str, *, move: bool) -> Changes:
    """Record an admitted write."""
    return {k: {"moving": True} if move else {"staging": True}}


def renew(rows: Ledger, k: str, new: Row) -> Changes | Refusal:
    """The base of a generation about to be published is in use, unless it is gone."""
    parent = rows[k].parent
    if not parent:
        return {}
    base = rows[parent]
    if base.fenced or base.deleting:
        return Refusal("integrity", "parent fenced")
    if base.tier == Tier.L3:
        return {parent: {"touched": new.touched, "cache_owner": new.tenant}}
    return {parent: {"touched": new.touched}}


def publish(rows: Ledger, k: str, tier: str, *, move: bool) -> Changes | Refusal:
    """Make renamed files the generation. ``move`` is what the caller decided at the start."""
    current = rows[k]
    if move:
        if current.fenced or not current.moving:
            return Refusal("integrity", "move invalidated")
        if mapped(rows, k):
            return Refusal("pinned", k)
    return {k: {"tier": tier, "staging": False, "moving": False}}


def undo(rows: Ledger, k: str, tier: str) -> Undo | None:
    """Settle a failed write. None keeps a generation that is already published."""
    current = rows.get(k)
    if current is None:
        return None
    if current.staging:
        return Undo({k: None}, everywhere=False)
    if current.moving:
        return Undo({k: {"moving": False}}, everywhere=False)
    # Published but still fenced: no teardown was requested, so nobody needs it.
    if current.fenced and tier == Tier.L1 and not pins(rows, k):
        return Undo({k: None}, everywhere=True)
    return None


def condemn(rows: Ledger, k: str, *, attested: bool) -> Changes | Refusal:
    """Mark before deleting any file, so that a restart finishes the removal."""
    row = rows[k]
    if pins(rows, k) or row.staging or row.moving or (row.fenced and not attested):
        return Refusal("pinned", k)
    return {k: {"deleting": True}}


def orphaned(rows: Ledger, tier: str, name: str) -> bool | Refusal:
    """Is this directory left over from an interrupted write, move or removal?"""
    if name in rows and rows[name].tier == tier:
        return False
    if not re.fullmatch("(?:stage-)?[a-f0-9]{64}", name):
        return Refusal("integrity", "unexpected artifact")
    return True
