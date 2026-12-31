"""Small, bounded, worker-local checkpoints. Not a witness or jail launcher.

The trusted adapter supplies immutable, quiesced images and a matching seal epoch.
A successful teardown callback must attest empty cgroup. Interrupted handoffs stay
fenced. The controller must fence old incarnations before startup and release a
mapping only AFTER unmap. Large shapes require a separate CoW adapter.
"""

import errno
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from secrets import token_hex
from typing import Any, Protocol

from swarmlab.sandbox import _bounded as bounds

from .snapshot_tiers import (
    SPACE_ERRNOS,
    TRANSIENT_ERRNOS,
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
    sync,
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

    def drop_image(self) -> None:
        """Free the buffers but keep the epochs and the mapping lease.

        Call only once the jail has its own copies, or will never be resumed.
        """
        self.image = replace(self.image, memory=b"", vmstate=b"", work=b"")
        self.pager = None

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
MAX_CHAIN_DEPTH = 4
MAX_EPOCH = (1 << 63) - 1
MAX_PROC_BYTES = 65536
_NAMES = ("mem", "vmstate", "work", "manifest")
_CORRUPTION_ERRNOS = frozenset(
    {
        errno.ENOENT,
        errno.ENOTDIR,
        errno.EISDIR,
        errno.ELOOP,
        errno.EACCES,
        errno.EPERM,
    }
)
_PENDING_LOCK = threading.Lock()
_PENDING_RELEASES: dict[Path, set[tuple[str, str]]] = {}


def _charge(files: dict[str, bytes]) -> int:
    data = sum(((len(v) + 4095) // 4096) * 4096 for v in files.values())
    # Base 8 KiB slack plus 4 KiB per 4 MiB for ext4 extent/indirect metadata blocks.
    slack = 8192 + (data // (4 << 20)) * 4096
    return slack + data


class FencedCapture(IntegrityError):
    def __init__(self, handle: GenerationHandle):
        self.handle = handle
        super().__init__("handoff incomplete; inspect generation before retry")


def _boot_id() -> str:
    return bounds.read(Path("/proc/sys/kernel/random/boot_id"), MAX_PROC_BYTES).decode().strip()


def _owner(pid: int) -> str:
    # Linux start ticks distinguish PID reuse within a boot.
    boot = _boot_id()
    fields = (
        bounds.read(Path(f"/proc/{pid}/stat"), MAX_PROC_BYTES).decode().rsplit(") ", 1)[1].split()
    )
    return f"{pid}:{boot}:{fields[19]}"


def _alive(owner: str) -> bool:
    parts = owner.split(":")
    if len(parts) != 3:
        return False
    try:
        pid = int(parts[0])
    except ValueError:
        return False
    if pid <= 0:
        return False
    boot = _boot_id()
    if parts[1] != boot:
        return False
    proc_dir = Path(f"/proc/{pid}")
    try:
        if proc_dir.stat().st_uid != os.geteuid():
            return False
        fields = (
            bounds.read((proc_dir / "stat"), MAX_PROC_BYTES).decode().rsplit(") ", 1)[1].split()
        )
    except (FileNotFoundError, ProcessLookupError):
        return False
    except PermissionError:
        # Under hidepid=1, a PID reused by another UID cannot own a lease in our
        # 0700 store; if same-UID or stat itself is denied, fail closed.
        try:
            return proc_dir.stat().st_uid == os.geteuid()
        except (FileNotFoundError, ProcessLookupError):
            return False
        except PermissionError:
            return True
    if len(fields) <= 19 or fields[0] in ("Z", "X", "x"):
        return False
    return f"{pid}:{boot}:{fields[19]}" == owner


def _snapshot(entries: dict[str, Entry]) -> dict[str, Entry]:
    return {k: replace(e, leases=dict(e.leases)) for k, e in entries.items()}


class LocalCheckpointEngine:
    def __init__(self, store: SnapshotStore):
        self.store = store
        self.quarantined: tuple[GenerationHandle, ...] = ()
        self.reconcile()

    def _defer_release(self, gid: str, token: str) -> None:
        with _PENDING_LOCK:
            _PENDING_RELEASES.setdefault(self.store.root, set()).add((gid, token))

    def _has_pending_releases(self) -> bool:
        with _PENDING_LOCK:
            return bool(_PENDING_RELEASES.get(self.store.root))

    def _drain_pending_releases(self) -> None:
        root = self.store.root
        with _PENDING_LOCK:
            pending = list(_PENDING_RELEASES.get(root, ()))
        if not pending:
            return
        changed = False
        for gid, tok in pending:
            current = self.store.entries.get(gid)
            if current and tok in current.leases:
                del current.leases[tok]
                current.mappings -= 1
                changed = True
        if changed:
            self.store.save()
        with _PENDING_LOCK:
            bucket = _PENDING_RELEASES.get(root)
            if bucket:
                for item in pending:
                    bucket.discard(item)
                if not bucket:
                    _PENDING_RELEASES.pop(root, None)

    def drain_pending_releases(self) -> None:
        """Retry releasing any lease tokens whose prior cleanup hit transient IO failure."""
        if not self._has_pending_releases():
            return
        with self.store.transaction():
            self._drain_pending_releases()

    def _release_lease(self, gid: str, token: str) -> None:
        s = self.store
        with s.transaction():
            current = s.entries.get(gid)
            # The token itself is the durable idempotency marker, even
            # when a previous save failed after replacing the ledger.
            if current and token in current.leases:
                del current.leases[token]
                current.mappings -= 1
                s.save()

    def _release_best_effort(
        self, gid: str, token: str, orig_exc: BaseException | None = None
    ) -> None:
        try:
            self._release_lease(gid, token)
        except Exception as cleanup_exc:
            self._defer_release(gid, token)
            if orig_exc is not None:
                orig_exc.add_note(
                    f"deferred lease release for {gid} after "
                    f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                )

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
        return {
            name: read(
                path / name,
                min(
                    e.charge, bounds.MAX_JSON_BYTES if name == "manifest" else bounds.MAX_FILE_BYTES
                ),
            )
            for name in _NAMES
        }

    def _load(self, k: str, entries: dict[str, Entry], depth: int = 0) -> tuple[Image, int]:
        if depth > MAX_CHAIN_DEPTH:
            raise IntegrityError("chain too long")
        e = entries[k]
        files = self._files(k, e)
        if digest(files["manifest"]) != e.digest or e.charge != _charge(files):
            raise IntegrityError("manifest")
        m: dict[str, Any] = bounds.loads(files.pop("manifest"))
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
                if type(start) is not int:
                    raise IntegrityError("invalid dirty offset")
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
            or type(image.epoch) is not int
            or type(image.disk_epoch) is not int
            or not 0 <= image.epoch <= MAX_EPOCH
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
        if self._has_pending_releases():
            with s.transaction():
                self._drain_pending_releases()
        k = pristine or token_hex(32)
        tier = Tier.L3 if pristine else Tier.L1
        pages: list[int] = []
        memory = image.memory
        base = ""
        parent_id = ""
        parent_lease: tuple[str, str] | None = None
        try:
            if parent:
                tok = token_hex(32)
                with s.transaction():
                    self._drain_pending_releases()
                    p = self._entry(parent)
                    if p.tier != Tier.L3 and (tenant, attempt) != (p.tenant, p.attempt):
                        raise CrossTenantAccessError("private parent")
                    self._validate_chain(p)
                    p.leases[tok] = _owner(os.getpid())
                    p.mappings += 1
                    parent_lease = (parent.id, tok)
                    s.save()
                    snapshot = _snapshot(s.entries)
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
                    base = snapshot[parent.id].digest
                    pages = [
                        i
                        for i in range(0, len(memory), _PAGE)
                        if memory[i : i + _PAGE] != prior.memory[i : i + _PAGE]
                    ]
                    memory = b"".join(memory[i : i + _PAGE] for i in pages)
                else:
                    self._release_best_effort(*parent_lease)
                    parent_lease = None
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
                pristine_tok = token_hex(32)
                pristine_leased = False
                pristine_snapshot: dict[str, Entry] = {}
                try:
                    with s.transaction():
                        if k in s.entries:
                            e = self._entry(h)
                            e.leases[pristine_tok] = _owner(os.getpid())
                            e.mappings += 1
                            pristine_leased = True
                            s.save()
                            pristine_snapshot = _snapshot(s.entries)
                    if pristine_leased:
                        self._load(k, pristine_snapshot)
                        with s.transaction():
                            e = self._entry(h)
                            e.touched = time.time_ns()
                            if pristine_tok in e.leases:
                                del e.leases[pristine_tok]
                                e.mappings -= 1
                            s.save()
                            pristine_leased = False
                        return h
                finally:
                    if pristine_leased:
                        self._release_best_effort(k, pristine_tok)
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
                release_lease=parent_lease,
            )
            parent_lease = None
            return h
        except BaseException as exc:
            if parent_lease is not None:
                self._release_best_effort(*parent_lease, exc)
                parent_lease = None
            raise
        finally:
            if parent_lease is not None:
                self._release_best_effort(*parent_lease)

    def _finalize_fenced(self, h: GenerationHandle, *, raise_fenced: bool) -> GenerationHandle:
        s = self.store
        token = token_hex(32)
        leased = False
        try:
            with s.operation():
                try:
                    with s.transaction():
                        self._drain_pending_releases()
                        e = self._entry(h, fenced=True)
                        self._validate_chain(e)
                        e.leases[token] = _owner(os.getpid())
                        e.mappings += 1
                        leased = True
                        s.save()
                        snapshot = _snapshot(s.entries)
                    self._load(h.id, snapshot)
                    with s.transaction():
                        entry = self._entry(h, fenced=True)
                        self._validate_chain(entry)
                        entry.fenced = False
                        if token in entry.leases:
                            del entry.leases[token]
                            entry.mappings -= 1
                        s.save()
                        leased = False
                except BaseException as inner_exc:
                    if leased:
                        self._release_best_effort(h.id, token, inner_exc)
                        leased = False
                    raise
            return h
        except BaseException as exc:
            # A failed directory fsync may follow a committed unfence. Never
            # strand an already available handle behind an ambiguous error.
            try:
                with s.transaction():
                    self._validate_chain(self._entry(h))
                return h
            except BaseException:
                pass
            if isinstance(exc, StorageSpaceError):
                raise
            if isinstance(exc, OSError):
                if exc.errno in SPACE_ERRNOS:
                    raise StorageSpaceError("pool full") from exc
                if exc.errno in TRANSIENT_ERRNOS:
                    raise
                if raise_fenced:
                    raise FencedCapture(h) from exc
                if exc.errno in _CORRUPTION_ERRNOS:
                    raise IntegrityError("corrupt generation") from exc
                raise
            if isinstance(exc, (IntegrityError, ValueError, KeyError, TypeError, CheckpointError)):
                if raise_fenced:
                    raise FencedCapture(h) from exc
                if isinstance(exc, CheckpointError):
                    raise
                raise IntegrityError("corrupt generation") from exc
            raise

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
        except Exception as exc:
            raise FencedCapture(h) from exc
        return self._finalize_fenced(h, raise_fenced=True)

    def fenced(self) -> tuple[GenerationHandle, ...]:
        """Return currently fenced, non-staging, non-deleting generations."""
        with self.store.transaction():
            return tuple(
                GenerationHandle(k, e.tenant, e.attempt, e.digest)
                for k, e in self.store.entries.items()
                if e.fenced and not e.staging and not e.deleting
            )

    def reverify_fenced(self, h: GenerationHandle, *, cgroup_empty: bool) -> GenerationHandle:
        """Trusted S5-B only, after confirmed empty cgroup. Re-verify and unfence h."""
        if cgroup_empty is not True:
            raise PinInUseError(h.id)
        with self.store.transaction():
            self._drain_pending_releases()
            current = self.store.entries.get(h.id)
            if current and not current.fenced and not current.deleting and not current.staging:
                self._validate_chain(self._entry(h))
                return h
        result = self._finalize_fenced(h, raise_fenced=False)
        self.quarantined = tuple(item for item in self.quarantined if item != h)
        return result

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
            self._drain_pending_releases()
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
        acquired = False

        def release() -> None:
            self._release_lease(handle.id, token)

        try:
            with s.operation():
                with s.transaction():
                    self._drain_pending_releases()
                    e = self._entry(handle)
                    self._validate_chain(e)
                    e.leases[token] = _owner(os.getpid())
                    e.mappings += 1
                    e.touched = time.time_ns()
                    acquired = True
                    s.save()
                    snapshot = _snapshot(s.entries)
                image, _ = self._load(handle.id, snapshot)
                with s.transaction():
                    self._validate_chain(self._entry(handle))
            return RestoredCheckpoint(
                image, release, pager_factory(image) if pager_factory else None
            )
        except BaseException as exc:
            if acquired:
                self._release_best_effort(handle.id, token, exc)
            raise

    def demote(self, handle: GenerationHandle, target_tier: Tier) -> None:
        s = self.store
        with s.operation():
            token = token_hex(32)
            leased = False
            try:
                with s.transaction():
                    self._drain_pending_releases()
                    e = self._entry(handle)
                    if target_tier != Tier.L2 or e.tier == Tier.L3:
                        raise StorageSpaceError("invalid demotion")
                    if e.tier == target_tier:
                        old = s.roots[Tier.L1] / handle.id
                        if old.exists():
                            secure_dir(old)
                            shutil.rmtree(old)
                        sync(s.roots[Tier.L1])
                        return
                    self._validate_chain(e)
                    s.check_unmapped(handle.id)
                    e.leases[token] = _owner(os.getpid())
                    e.mappings += 1
                    leased = True
                    s.save()
                    snapshot = _snapshot(s.entries)
                    target = replace(e, tier=target_tier)
                self._load(handle.id, snapshot)
                files = self._files(handle.id, snapshot[handle.id])
                if digest(files["manifest"]) != target.digest or bounds.loads(files["manifest"])[
                    "hashes"
                ] != {n: digest(files[n]) for n in _NAMES[:-1]}:
                    raise IntegrityError("source changed")
                s.stage(handle.id, target, files, release_lease=(handle.id, token))
                leased = False
            except BaseException as exc:
                if leased:
                    self._release_best_effort(handle.id, token, exc)
                    leased = False
                raise
            finally:
                if leased:
                    self._release_best_effort(handle.id, token)

    def reap(self, handle: GenerationHandle) -> None:
        with self.store.transaction():
            self._drain_pending_releases()
            if handle.id in self.store.entries:
                self._entry(handle, deleting=True)
                self.store.remove(handle.id)

    def _reverify_suspect(self, k: str) -> None:
        s = self.store
        token = token_hex(32)
        leased = False
        with s.operation():
            try:
                with s.transaction():
                    current = s.entries.get(k)
                    if not current or current.fenced or current.deleting or current.staging:
                        return
                    try:
                        self._validate_chain(current)
                    except IntegrityError:
                        current.fenced = True
                        s.save()
                        return
                    current.leases[token] = _owner(os.getpid())
                    current.mappings += 1
                    leased = True
                    s.save()
                    fresh = _snapshot(s.entries)
                corrupt = False
                try:
                    self._load(k, fresh)
                except (IntegrityError, ValueError, KeyError, TypeError):
                    corrupt = True
                except OSError as exc:
                    if exc.errno in SPACE_ERRNOS:
                        raise StorageSpaceError("pool full") from exc
                    if exc.errno in _CORRUPTION_ERRNOS:
                        corrupt = True
                    else:
                        raise
                with s.transaction():
                    current = s.entries.get(k)
                    if current and token in current.leases:
                        del current.leases[token]
                        current.mappings -= 1
                        if corrupt:
                            current.fenced = True
                        s.save()
                    leased = False
            except BaseException as exc:
                if leased:
                    self._release_best_effort(k, token, exc)
                    leased = False
                raise
            finally:
                if leased:
                    self._release_best_effort(k, token)

    def reconcile(self) -> None:
        s = self.store
        # Controller must fence dead worker jails before recovery. Shared
        # clients in the same PID namespace retain their live mapping leases.
        with s.operation(sweep=True), s.transaction():
            self._drain_pending_releases()
            deleting: list[str] = []
            for k, e in list(s.entries.items()):
                if e.staging:
                    del s.entries[k]
                    continue
                if e.deleting:
                    deleting.append(k)
                    continue
                e.moving = False
                e.leases = {t: o for t, o in e.leases.items() if _alive(o)}
                e.mappings = len(e.leases)
            for k in deleting:
                for root in s.roots.values():
                    path = root / k
                    if path.exists():
                        secure_dir(path)
                        shutil.rmtree(path)
                    sync(root)
                del s.entries[k]
            s.save()
            s.sweep()
            snapshot = _snapshot(s.entries)
        suspects: list[str] = []
        for k, e in snapshot.items():
            if e.fenced or e.deleting:
                continue
            try:
                self._load(k, snapshot)
            except (IntegrityError, ValueError, KeyError, TypeError):
                suspects.append(k)
            except OSError as exc:
                if exc.errno in SPACE_ERRNOS:
                    raise StorageSpaceError("pool full") from exc
                if exc.errno in _CORRUPTION_ERRNOS:
                    suspects.append(k)
                else:
                    raise
        for k in suspects:
            self._reverify_suspect(k)
        with s.transaction():
            fenced_changed = False
            for e in s.entries.values():
                if e.fenced or e.deleting or e.staging:
                    continue
                try:
                    self._validate_chain(e)
                except IntegrityError:
                    e.fenced = True
                    fenced_changed = True
            self.quarantined = tuple(
                GenerationHandle(k, e.tenant, e.attempt, e.digest)
                for k, e in s.entries.items()
                if e.fenced and not e.staging and not e.deleting
            )
            if fenced_changed:
                s.save()
