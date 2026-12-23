"""Small, bounded, worker-local checkpoints. Not a witness or jail launcher.

The trusted adapter supplies immutable, quiesced images and a matching seal epoch.
A successful teardown callback must attest empty cgroup. Interrupted handoffs stay
fenced. The controller must fence old incarnations before startup and release a
mapping only AFTER unmap. Large shapes require a separate CoW adapter.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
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
        """Controller barrier after guest bootstrap, before exposing a thawed session."""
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


class LocalCheckpointEngine:
    def __init__(self, store: SnapshotStore):
        self.store = store
        self.reconcile()

    def _entry(self, h: GenerationHandle) -> Entry:
        e = self.store.entries.get(h.id)
        if not e or e.digest != h.manifest or e.fenced:
            raise IntegrityError("missing or fenced generation")
        if (e.tenant, e.attempt) != (h.tenant, h.attempt):
            raise CrossTenantAccessError("owner mismatch")
        return e

    def _files(self, k: str) -> dict[str, bytes]:
        path = self.store.path(k)
        secure_dir(path)
        return {name: read(path / name) for name in _NAMES}

    def _load(self, k: str, depth: int = 0) -> tuple[Image, int]:
        if depth > 4:
            raise IntegrityError("chain too long")
        e = self.store.entries[k]
        files = self._files(k)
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
            base = self.store.entries[e.parent]
            if (
                base.fenced
                or base.digest != m["base"]
                or (base.tier != Tier.L3 and (base.tenant, base.attempt) != (e.tenant, e.attempt))
            ):
                raise IntegrityError("parent binding")
            prior, distance = self._load(e.parent, depth + 1)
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
        self._shape(result)
        return result, distance

    def _shape(self, image: Image) -> None:
        if (
            not image.layout
            or image.epoch < 0
            or image.epoch != image.disk_epoch
            or not image.memory
            or not image.vmstate
            or not image.work
        ):
            raise IntegrityError("incomplete seal")
        if len(image.memory) > self.store.limits.memory or len(image.work) > self.store.limits.disk:
            raise QuotaExceededError("logical shape")

    def publish_pristine(self, key: PristineKey, image: Image) -> GenerationHandle:
        """Trusted provisioning only. No private capture can enter this namespace."""
        if not all(asdict(key).values()) or image.epoch != 0:
            raise IntegrityError("invalid pristine identity")
        with self.store.transaction():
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
            p = self._entry(parent)
            if p.tier != Tier.L3 and (tenant, attempt) != (p.tenant, p.attempt):
                raise CrossTenantAccessError("private parent")
            prior, depth = self._load(parent.id)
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
        if k in s.entries:
            self._entry(h).touched = time.time_ns()
            self._load(k)
            s.save()
            return h
        charge = _charge(files)
        s.reserve(tier, tenant, attempt, charge, parent_id)
        if parent_id:
            ancestor = s.entries[parent_id]
            ancestor.touched = time.time_ns()
            if ancestor.tier == Tier.L3:
                ancestor.cache_owner = tenant
        s.publish(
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
        with self.store.transaction():
            h = self._capture(tenant, attempt, image, parent)
        if teardown() is not True:
            raise CheckpointError("surviving jail: generation fenced")
        with self.store.transaction():
            self.store.entries[h.id].fenced = False
            self.store.save()
        return h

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
        with s.transaction():
            e = self._entry(handle)
            image, _ = self._load(handle.id)
            e.mappings += 1
            e.touched = time.time_ns()
            s.save()
        released = False

        def release() -> None:
            nonlocal released
            with s.transaction():
                if not released:
                    entry = s.entries[handle.id]
                    if entry.mappings <= 0:
                        raise IntegrityError("pin underflow")
                    entry.mappings -= 1
                    # On an ambiguous fsync retain debt rather than decrement twice.
                    released = True
                    s.save()

        try:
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
            s.reserve(target_tier, e.tenant, e.attempt, e.charge)
            self._load(handle.id)
            files = self._files(handle.id)
            if digest(files["manifest"]) != e.digest or json.loads(files["manifest"])["hashes"] != {
                n: digest(files[n]) for n in _NAMES[:-1]
            }:
                raise IntegrityError("source changed")
            s.publish(handle.id, replace(e, tier=target_tier), files)

    def reap(self, handle: GenerationHandle) -> None:
        with self.store.transaction():
            if handle.id in self.store.entries:
                self._entry(handle)
                self.store.remove(handle.id)

    def reconcile(self) -> None:
        s = self.store
        with s.transaction():
            s.sweep()
            corrupt = False
            for k, e in s.entries.items():
                s.check(e.tenant, e.attempt, 0)
                try:
                    self._load(k)
                except (IntegrityError, OSError):
                    e.fenced = True
                    corrupt = True
            if corrupt:
                s.save()
                raise IntegrityError("quarantined corrupt checkpoint chain")
