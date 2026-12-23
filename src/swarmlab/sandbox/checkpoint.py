"""Small, bounded, worker-local checkpoints. Not a witness or jail launcher.

The trusted adapter supplies immutable, quiesced images and a matching seal epoch.
A successful teardown callback must attest empty cgroup. Interrupted handoffs stay
fenced. The controller must fence old incarnations before startup and release a
mapping only AFTER unmap. Large shapes require a separate CoW adapter.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from secrets import token_hex
from typing import Any, Protocol

from .snapshot_tiers import (
    CheckpointError,
    CrossTenantAccessError,
    Entry,
    IntegrityError,
    PinInUseError,
    QuotaExceededError,
    SnapshotStore,
    StorageSpaceError,
    Tier,
    digest,
    encode,
    read,
    secure_dir,
)


@dataclass(frozen=True)
class GenerationHandle:
    id: str
    tenant: str
    attempt: str
    manifest: str


@dataclass(frozen=True)
class Image:
    memory: bytes
    vmstate: bytes
    work: bytes
    epoch: int
    disk_epoch: int
    layout: str


@dataclass(frozen=True)
class PristineKey:
    kernel: str
    rootfs: str
    repository: str
    commit: str
    boot: str
    agent: str
    firecracker: str
    cpu: str
    devices: str
    shape: str


@dataclass
class RestoredCheckpoint:
    image: Image
    release: Callable[[], None]
    pager: object | None = None

    def require_ready(self, *, clock_ok: bool, reseeded: bool, fresh_bridge: bool) -> None:
        """S5-B owns the single-live-owner session/epoch CAS before restore.
        S5-A pins bytes only. On failure S5-B must fence the jail, confirm
        empty cgroup and unmap before release; never expose or retry it."""
        if clock_ok is not True or reseeded is not True or fresh_bridge is not True:
            raise IntegrityError("guest readiness failed; fence jail before release")


PagerFactory = Callable[[Image], object]


class CheckpointEngine(Protocol):
    def capture(
        self,
        tenant: str,
        attempt: str,
        image: Image,
        *,
        teardown: Callable[[], bool],
        parent: GenerationHandle | None = None,
    ) -> GenerationHandle: ...
    def restore(
        self,
        handle: GenerationHandle,
        *,
        tenant: str,
        attempt: str,
        pager_factory: PagerFactory | None = None,
    ) -> RestoredCheckpoint: ...
    def demote(self, handle: GenerationHandle, target_tier: Tier) -> None: ...
    def reap(self, handle: GenerationHandle) -> None: ...
    def reconcile(self) -> None: ...


_PAGE = 4096
_NAMES = ("mem", "vmstate", "work", "manifest")


def _charge(files: dict[str, bytes]) -> int:
    return 8192 + sum(((len(v) + 4095) // 4096) * 4096 for v in files.values())


class FencedCapture(IntegrityError):
    def __init__(self, handle: GenerationHandle):
        self.handle = handle
        super().__init__("handoff incomplete; inspect generation before retry")


def _owner(pid: int) -> str:
    # Linux start ticks distinguish PID reuse within a boot.
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    return f"{pid}:{boot}:{fields[19]}"


def _alive(owner: str) -> bool:
    try:
        return owner == _owner(int(owner.split(":")[0]))
    except (FileNotFoundError, ProcessLookupError):
        return False


class LocalCheckpointEngine:
    def __init__(self, store: SnapshotStore):
        self.store = store
        self.reconcile()

    def _entry(self, h: GenerationHandle, *, fenced: bool = False, deleting: bool = False) -> Entry:
        e = self.store.entries.get(h.id)
        if (
            not e
            or e.digest != h.manifest
            or e.fenced != fenced
            or e.staging
            or (e.deleting and not deleting)
        ):
            raise IntegrityError("missing or fenced generation")
        if (e.tenant, e.attempt) != (h.tenant, h.attempt):
            raise CrossTenantAccessError("owner mismatch")
        return e

    def _files(self, k: str, e: Entry) -> dict[str, bytes]:
        path = self.store.roots[Tier(e.tier)] / k
        secure_dir(path)
        return {name: read(path / name) for name in _NAMES}

    def _load(self, k: str, entries: dict[str, Entry], depth: int = 0) -> tuple[Image, int]:
        if depth > 4:
            raise IntegrityError("chain too long")
        e = entries[k]
        files = self._files(k, e)
        if digest(files["manifest"]) != e.digest or e.charge != _charge(files):
            raise IntegrityError("manifest")
        m: dict[str, Any] = json.loads(files.pop("manifest"))
        if (
            (m["id"], m["tenant"], m["attempt"], m["parent"]) != (k, e.tenant, e.attempt, e.parent)
            or m["epoch"] != m["disk_epoch"]
            or m["hashes"] != {n: digest(v) for n, v in files.items()}
        ):
            raise IntegrityError("generation binding")
        memory = files["mem"]
        distance = 0
        if e.parent:
            base = entries[e.parent]
            if (
                base.fenced
                or base.deleting
                or base.staging
                or base.digest != m["base"]
                or (base.tier != Tier.L3 and (base.tenant, base.attempt) != (e.tenant, e.attempt))
            ):
                raise IntegrityError("parent binding")
            prior, distance = self._load(e.parent, entries, depth + 1)
            distance += 1
            if m["layout"] != prior.layout or m["epoch"] <= prior.epoch:
                raise IntegrityError("incompatible base")
            merged = bytearray(prior.memory)
            offset = 0
            for start in m["pages"]:
                count = min(_PAGE, len(merged) - start)
                if start < 0 or start % _PAGE or count <= 0 or offset + count > len(memory):
                    raise IntegrityError("dirty range")
                merged[start : start + count] = memory[offset : offset + count]
                offset += count
            if offset != len(memory):
                raise IntegrityError("delta length")
            memory = bytes(merged)
        if digest(memory) != m["full"]:
            raise IntegrityError("materialization")
        result = Image(
            memory, files["vmstate"], files["work"], m["epoch"], m["disk_epoch"], m["layout"]
        )
        self._shape(result, admission=False)
        return result, distance

    def _shape(self, image: Image, *, admission: bool = True) -> None:
        if (
            not image.layout
            or image.epoch < 0
            or image.epoch != image.disk_epoch
            or not image.memory
            or not image.vmstate
            or not image.work
        ):
            raise IntegrityError("incomplete seal")
        if admission and (
            len(image.memory) > self.store.limits.memory or len(image.work) > self.store.limits.disk
        ):
            raise QuotaExceededError("logical shape")

    def publish_pristine(self, key: PristineKey, image: Image) -> GenerationHandle:
        """Trusted provisioning only. No private capture can enter this namespace."""
        if not all(asdict(key).values()) or image.epoch != 0:
            raise IntegrityError("invalid pristine identity")
        with self.store.operation():
            return self._capture("", "", image, None, digest(encode(asdict(key))))

    def _capture(
        self,
        tenant: str,
        attempt: str,
        image: Image,
        parent: GenerationHandle | None,
        pristine: str = "",
    ) -> GenerationHandle:
        self._shape(image)
        s = self.store
        k = pristine or token_hex(32)
        tier = Tier.L3 if pristine else Tier.L1
        pages: list[int] = []
        memory = image.memory
        base = ""
        parent_id = ""
        if parent:
            with s.transaction():
                p = self._entry(parent)
                snapshot = s.entries
            if p.tier != Tier.L3 and (tenant, attempt) != (p.tenant, p.attempt):
                raise CrossTenantAccessError("private parent")
            prior, depth = self._load(parent.id, snapshot)
            if (
                image.epoch <= prior.epoch
                or image.layout != prior.layout
                or len(memory) != len(prior.memory)
                or len(image.work) != len(prior.work)
            ):
                raise IntegrityError("shape or epoch changed")
            # Compare complete pages, including zeroes. No sparse-hole inference or
            # dependency on a dirty bitmap surviving a failed capture. Rebase at four.
            if depth < 4:
                parent_id = parent.id
                base = p.digest
                pages = [
                    i
                    for i in range(0, len(memory), _PAGE)
                    if memory[i : i + _PAGE] != prior.memory[i : i + _PAGE]
                ]
                memory = b"".join(memory[i : i + _PAGE] for i in pages)
        files = {"mem": memory, "vmstate": image.vmstate, "work": image.work}
        files["manifest"] = encode(
            dict(
                id=k,
                tenant=tenant,
                attempt=attempt,
                parent=parent_id,
                base=base,
                pages=pages,
                layout=image.layout,
                epoch=image.epoch,
                disk_epoch=image.disk_epoch,
                full=digest(image.memory),
                hashes={n: digest(v) for n, v in files.items()},
            )
        )
        h = GenerationHandle(k, tenant, attempt, digest(files["manifest"]))
        if pristine:
            with s.transaction():
                snapshot = s.entries
                if k in snapshot:
                    self._entry(h)
            if k in snapshot:
                self._load(k, snapshot)
                with s.transaction():
                    self._entry(h).touched = time.time_ns()
                    s.save()
                return h
        charge = _charge(files)
        s.stage(
            k,
            Entry(
                tenant,
                attempt,
                tier,
                h.manifest,
                parent_id,
                charge,
                time.time_ns(),
                fenced=not pristine,
            ),
            files,
        )
        return h

    def capture(
        self,
        tenant: str,
        attempt: str,
        image: Image,
        *,
        teardown: Callable[[], bool],
        parent: GenerationHandle | None = None,
    ) -> GenerationHandle:
        if not tenant or not attempt:
            raise CrossTenantAccessError("empty identity")
        with self.store.operation():
            h = self._capture(tenant, attempt, image, parent)
        try:
            if teardown() is not True:
                raise CheckpointError("surviving jail")
            with self.store.operation():
                with self.store.transaction():
                    self._entry(h, fenced=True)
                    snapshot = self.store.entries
                self._load(h.id, snapshot)
                with self.store.transaction():
                    entry = self._entry(h, fenced=True)
                    self._validate_chain(entry)
                    entry.fenced = False
                    self.store.save()
        except Exception as exc:
            # A failed directory fsync may follow a committed unfence. Never
            # strand an already available handle behind an ambiguous error.
            try:
                with self.store.transaction():
                    self._validate_chain(self._entry(h))
            except CheckpointError:
                raise FencedCapture(h) from exc
        return h

    def _validate_chain(self, e: Entry) -> None:
        while e.parent:
            e = self.store.entries[e.parent]
            if e.fenced or e.deleting or e.staging:
                raise IntegrityError("ancestor unavailable")

    def discard_fenced(self, h: GenerationHandle, *, cgroup_empty: bool) -> None:
        """Trusted S5-B only, after ownership CAS, teardown and evidence retention."""
        if cgroup_empty is not True:
            raise PinInUseError(h.id)
        with self.store.transaction():
            if h.id in self.store.entries:
                self._entry(h, fenced=True, deleting=True)
                self.store.remove(h.id, attested=True)

    def restore(
        self,
        handle: GenerationHandle,
        *,
        tenant: str,
        attempt: str,
        pager_factory: PagerFactory | None = None,
    ) -> RestoredCheckpoint:
        if not tenant or not attempt or (tenant, attempt) != (handle.tenant, handle.attempt):
            raise CrossTenantAccessError("restore binding")
        s = self.store
        token = token_hex(32)

        def release() -> None:
            with s.transaction():
                current = s.entries.get(handle.id)
                # The token itself is the durable idempotency marker, even
                # when a previous save failed after replacing the ledger.
                if current and token in current.leases:
                    del current.leases[token]
                    current.mappings -= 1
                    s.save()

        try:
            with s.operation():
                with s.transaction():
                    e = self._entry(handle)
                    self._validate_chain(e)
                    e.leases[token] = _owner(os.getpid())
                    e.mappings += 1
                    e.touched = time.time_ns()
                    s.save()
                    snapshot = s.entries
                image, _ = self._load(handle.id, snapshot)
                with s.transaction():
                    self._validate_chain(self._entry(handle))
            return RestoredCheckpoint(
                image, release, pager_factory(image) if pager_factory else None
            )
        except BaseException:
            release()
            raise

    def demote(self, handle: GenerationHandle, target_tier: Tier) -> None:
        s = self.store
        with s.transaction():
            e = self._entry(handle)
            if target_tier != Tier.L2 or e.tier == Tier.L3:
                raise StorageSpaceError("invalid demotion")
            if e.tier == target_tier:
                return
            for mapped in s.entries.values():
                if not mapped.mappings:
                    continue
                ancestor = mapped
                while ancestor is not e and ancestor.parent:
                    ancestor = s.entries[ancestor.parent]
                if ancestor is e:
                    raise PinInUseError(handle.id)
            snapshot = s.entries
        with s.operation():
            self._load(handle.id, snapshot)
            files = self._files(handle.id, e)
            if digest(files["manifest"]) != e.digest or json.loads(files["manifest"])["hashes"] != {
                n: digest(files[n]) for n in _NAMES[:-1]
            }:
                raise IntegrityError("source changed")
            s.stage(handle.id, replace(e, tier=target_tier), files)

    def reap(self, handle: GenerationHandle) -> None:
        with self.store.transaction():
            if handle.id in self.store.entries:
                self._entry(handle, deleting=True)
                self.store.remove(handle.id)

    def reconcile(self) -> None:
        s = self.store
        # Controller must fence dead worker jails before recovery. Shared
        # clients in the same PID namespace retain their live mapping leases.
        with s.operation(sweep=True), s.transaction():
            for k, e in list(s.entries.items()):
                if e.staging:
                    del s.entries[k]
                    continue
                e.moving = False
                e.leases = {t: o for t, o in e.leases.items() if _alive(o)}
                e.mappings = len(e.leases)
            s.save()
            s.sweep()
            snapshot = s.entries
        bad = set[str]()
        for k, e in snapshot.items():
            if e.fenced or e.deleting:
                continue
            try:
                self._load(k, snapshot)
            except (IntegrityError, OSError, ValueError, KeyError, TypeError):
                bad.add(k)
        with s.transaction():
            for k in bad:
                current = s.entries.get(k)
                if (
                    current
                    and current.tier == snapshot[k].tier
                    and current.digest == snapshot[k].digest
                ):
                    current.fenced = True
            for e in s.entries.values():
                try:
                    self._validate_chain(e)
                except IntegrityError:
                    e.fenced = True
            self.quarantined = tuple(
                GenerationHandle(k, e.tenant, e.attempt, e.digest)
                for k, e in s.entries.items()
                if e.fenced and not e.staging
            )
            if self.quarantined:
                s.save()
