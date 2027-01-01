"""Node-local Firecracker worker. Bind on loopback or a private IPv4 interface.

Systemd deployment notes:
- Always set `KillMode=control-group` in the service unit so stopping or restarting
  the worker daemon terminates every jailed Firecracker child in its cgroup tree.
- Provide `SWARMLAB_WORKER_TOKEN` (at least 32 bytes) via a `0600` EnvironmentFile.

Public Witness receipts (opt-in):
- Configure --witness-key-file, --witness-key-id and --witness-node-alias (or
  SWARMLAB_WITNESS_KEY_FILE, SWARMLAB_WITNESS_KEY_ID and SWARMLAB_WITNESS_NODE_ALIAS).
  Distribute the pin independently. Use a jailed worker: the default unjailed
  runner cannot attest security acceptance.
- The node name (default: the host name) is private. So is its first label if
  it has dots and is not an IP address: kiln-7 of kiln-7.internal.example. The
  rest of the domain is not checked. A form equal to the alias (ignoring case)
  is public. Alias, key ID, labels and nonce must not contain a private form.
  Case is ignored, and '-', '_' and '.' count as the same separator; a name
  with its separators removed (kiln7) is not recognised.
- Use a distinctive node name. A short node name or first label can stop startup
  if it occurs in the alias or key ID ("invalid public Witness identity"), or
  refuse requests with ordinary IDs and nonces that happen to contain it.
- Daemon and run IDs are always private. dvr_manifest_sha256 is compared with the
  daemon ID only; other digests, the signature and the timestamp are not compared.
- In a pinned primary /v1/verify request with a fresh request_nonce, include
  public_receipt: {fact_id, attempt_public_id, optional dvr_manifest_sha256}.
  Use only public labels. Publish only the returned public_receipt string, never
  the private envelope. Null plus public_receipt_error means no record was issued;
  private_identifier means that the signed record failed the comparisons above.
- v1 binds pass/fail to source commit, patch and command, not a measured number,
  problem ID, exit code or mirror digest. Pass means a clean exit 0 under judge
  settings (metric_key, parse_mode, problem_id) absent from the record; the
  publisher must set metric_key and problem_id where applicable.
  The daemon stores no nonces. A live
  verifier must supply expected_request_nonce and consume each challenge once;
  the exhibit rejects shared nonces within one bundle.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import resource
import shlex
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Future, wait
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import FrameType
from typing import Literal, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarmlab.adapters.flashprove import DEFAULT_ALLOWED_PATHS, DEFAULT_FROZEN_PATHS
from swarmlab.adapters.flashprove2 import BASE_SHA, FP2_PACKS
from swarmlab.adapters.yukon_commit_golf import MIN_LANDLOCK_ABI, is_commit_golf_request
from swarmlab.contracts.fp2 import fp2_hostile_command_allowed, fp2_screen_command_allowed
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import (
    witness_envelope_signing_payload,
    witness_receipt_signing_payload,
)
from swarmlab.contracts.public_receipt import (
    PUBLIC_RECEIPT_SCHEMA_V1,
    Digest,
    PinnedKeyring,
    PinnedPublicKey,
    PublicWitnessReceipt,
    canonical_public_receipt_bytes,
    project_from_witness_fields,
    sign_public_witness_receipt,
    verify_public_witness_receipt,
)
from swarmlab.contracts.witness_output import observe_verifier_output
from swarmlab.contracts.worker_limits import MAX_EXEC_CMD_CHARS
from swarmlab.core.hibernation import EventSink, SessionCapabilities, ThinkPhase
from swarmlab.core.thin_storage import RETIRING, ThinPressure, ThinUnavailable
from swarmlab.core.witness_pool import Pool, accepts_shape
from swarmlab.sandbox import _bounded as _sandbox_bounds
from swarmlab.sandbox.checkpoint import CheckpointEngine, Image, LocalCheckpointEngine
from swarmlab.sandbox.firecracker import (
    LEGACY_RUNNER_WORK_MIB,
    RAMDISK,
    CommandResult,
    FirecrackerBackend,
    FirecrackerInteractiveSession,
    FirecrackerSnapshotPool,
    GuestTimeoutError,
    GuestTransportError,
    RestoreMiss,
    RunReceipt,
    _read_cgroup_populated,  # pyright: ignore[reportPrivateUsage]
    _UnixHTTP,  # pyright: ignore[reportPrivateUsage]  # same transport as VM boot
    is_memory_backed_fs,
    reclaim_vm,
    validate_kernel,
)
from swarmlab.sandbox.flashprove_mirror import build_narrow_mirror, fp2_budget
from swarmlab.sandbox.gpu_slot_pool import (
    GpuDiscoveryError,
    GpuLease,
    GpuPoolExhausted,
    GpuSlotPool,
    discover_nvidia_gpus,
    parse_gpu_device_specs,
)
from swarmlab.sandbox.hibernation_adapter import (
    Admission,
    FirecrackerHibernationAdapter,
    Manifest,
)
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from swarmlab.sandbox.protocol import ExecutionRequest
from swarmlab.sandbox.snapshot_tiers import Limits, SnapshotStore
from swarmlab.sandbox.storage_hygiene import (
    DEFAULT_MIN_AGE_S,
    probe_storage,
    thin_usage_from_blocks,
)
from swarmlab.sandbox.thin_storage import DmThinPool, ThinPoolConfig, maintenance_budget, pressure

from .ed25519 import Ed25519KeyPair, generate_keypair, keypair_from_seed
from .hibernation import (
    GuestAdapter,
    GuestReadiness,
    HibernationConfig,
    HibernationController,
    HibernationRejected,
    PressureSampler,
    make_host_sampler,
    monotonic_ms,
    projected_used_pct,
)
from .host_pressure import HostPressureSnapshot, sample_host_pressure
from .worker_ticket import TicketEnforcer

MIN_WORKER_TOKEN_BYTES = 32
MAX_STAGING_MIB = 4096
MAX_STAGING_FILES = 1_048_576
_ASCII_DECIMAL_RE = re.compile(r"^[0-9]+$", re.ASCII)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_COPY_CHUNK_BYTES = 65536
_BUILD_SHA_ENV = "SWARMLAB_BUILD_SHA"
_BUILD_SHA_MAX_LEN = 128
_GIT_HEAD_HEX_RE = re.compile(r"^[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?$", re.ASCII)
_GIT_META_MAX_BYTES = 4096
_GIT_PACKED_REFS_MAX_BYTES = 4 * 1024 * 1024
_GIT_MAX_SYMREF_DEPTH = 10


def _normalize_build_sha(raw: str) -> str | None:
    candidate = raw.strip()
    if not candidate or len(candidate) > _BUILD_SHA_MAX_LEN:
        return None
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return None
    return candidate


def _validate_build_sha(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("build_sha must be a string")
    if (
        not value
        or value != value.strip()
        or len(value) > _BUILD_SHA_MAX_LEN
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise ValueError(
            "build_sha must be a non-empty string without whitespace or control characters"
        )
    return value


def _read_bounded_text_status(path: Path, max_bytes: int) -> tuple[bool, str | None]:
    """Read a regular UTF-8 file up to ``max_bytes`` without blocking on FIFOs.

    Returns ``(exists, content)`` where ``exists`` is ``False`` only when the
    path does not exist (``ENOENT``/``ENOTDIR``). Nonregular files (FIFOs,
    devices, sockets, directories), symlinks, unreadable/oversized files, and
    invalid UTF-8 return ``(True, None)``.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, NotADirectoryError):
        return False, None
    except (OSError, ValueError):
        return True, None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            return True, None
        handle = os.fdopen(fd, "rb")
        fd = -1
        with handle:
            raw = handle.read(max_bytes + 1)
    except (OSError, ValueError):
        return True, None
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
    if len(raw) > max_bytes:
        return True, None
    try:
        return True, raw.decode("utf-8")
    except UnicodeDecodeError:
        return True, None


def _read_bounded_text(path: Path, max_bytes: int) -> str | None:
    return _read_bounded_text_status(path, max_bytes)[1]


def _parse_symbolic_ref(line: str) -> str | None:
    if not line.startswith("ref:"):
        return None
    ref_name = line[4:].strip()
    if not ref_name or "\x00" in ref_name or ref_name.startswith("/"):
        return None
    try:
        ref_parts = Path(ref_name).parts
    except ValueError:
        return None
    if not ref_parts or any(part in ("", ".", "..") for part in ref_parts):
        return None
    return ref_name


def _probe_git_dir_head(start_dir: Path) -> str | None:
    """Pure-Python read-only fallback that resolves HEAD from .git metadata."""
    try:
        current = start_dir.resolve()
    except (OSError, ValueError, RuntimeError):
        return None

    git_dir: Path | None = None
    for parent in (current, *current.parents):
        dot_git = parent / ".git"
        try:
            st = dot_git.lstat()
        except (OSError, ValueError):
            continue
        try:
            if stat.S_ISDIR(st.st_mode):
                git_dir = dot_git.resolve()
            elif stat.S_ISREG(st.st_mode):
                content = _read_bounded_text(dot_git, _GIT_META_MAX_BYTES)
                if content is None:
                    return None
                lines = content.splitlines()
                first_line = lines[0].strip() if lines else ""
                if not first_line.startswith("gitdir:"):
                    return None
                raw_gitdir = first_line[len("gitdir:") :].strip()
                if not raw_gitdir or "\x00" in raw_gitdir:
                    return None
                candidate = (parent / raw_gitdir).resolve()
                if not candidate.is_dir():
                    return None
                git_dir = candidate
            else:
                return None
        except (OSError, ValueError, RuntimeError):
            return None
        break

    if git_dir is None:
        return None

    head_text = _read_bounded_text(git_dir / "HEAD", _GIT_META_MAX_BYTES)
    if head_text is None:
        return None
    head_line = head_text.strip()
    if _GIT_HEAD_HEX_RE.fullmatch(head_line):
        return head_line.lower()

    ref_name = _parse_symbolic_ref(head_line)
    if ref_name is None:
        return None

    search_dirs: list[Path] = [git_dir]
    common_exists, common_raw = _read_bounded_text_status(
        git_dir / "commondir", _GIT_META_MAX_BYTES
    )
    if common_exists:
        if common_raw is None:
            return None
        common_str = common_raw.strip()
        if not common_str or "\x00" in common_str:
            return None
        try:
            common_dir = (git_dir / common_str).resolve()
            if not common_dir.is_dir():
                return None
            if common_dir != git_dir:
                search_dirs.append(common_dir)
        except (OSError, ValueError, RuntimeError):
            return None

    seen_refs: set[str] = {ref_name}
    for _ in range(_GIT_MAX_SYMREF_DEPTH):
        followed_symref = False
        for base in search_dirs:
            try:
                candidate_path = base / ref_name
                ref_path = candidate_path.resolve()
                ref_path.relative_to(base)
            except (OSError, ValueError, RuntimeError):
                return None
            exists, ref_text = _read_bounded_text_status(candidate_path, _GIT_META_MAX_BYTES)
            if not exists:
                continue
            # Loose ref takes precedence over packed-refs; never fall back to an
            # obsolete packed-refs entry if the loose ref is unreadable, corrupt,
            # nonregular, or a dangling/cyclic symbolic ref.
            if ref_text is None:
                return None
            ref_line = ref_text.strip()
            if _GIT_HEAD_HEX_RE.fullmatch(ref_line):
                return ref_line.lower()
            next_ref = _parse_symbolic_ref(ref_line)
            if next_ref is None or next_ref in seen_refs:
                return None
            seen_refs.add(next_ref)
            ref_name = next_ref
            followed_symref = True
            break

        if followed_symref:
            continue

        packed_base = search_dirs[-1]
        packed_text = _read_bounded_text(packed_base / "packed-refs", _GIT_PACKED_REFS_MAX_BYTES)
        if packed_text is not None:
            for line in packed_text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "^")):
                    continue
                parts = stripped.split(None, 1)
                if (
                    len(parts) == 2
                    and parts[1] == ref_name
                    and _GIT_HEAD_HEX_RE.fullmatch(parts[0])
                ):
                    return parts[0].lower()
        return None

    return None


def resolve_build_sha(
    *,
    repo_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 2.0,
) -> str | None:
    """Resolve the worker build SHA once at startup without raising or blocking.

    Resolution order:
    1. ``SWARMLAB_BUILD_SHA`` environment override (when non-empty).
    2. Safe read-only ``git rev-parse --verify HEAD`` against the source checkout.
    3. Pure-Python read-only ``.git`` metadata probe fallback.
    4. ``None`` when unavailable.
    """
    log = logging.getLogger(__name__)
    environ = os.environ if env is None else env
    raw_env = environ.get(_BUILD_SHA_ENV)
    if raw_env is not None:
        stripped = raw_env.strip()
        if stripped:
            normalized = _normalize_build_sha(stripped)
            if normalized is None:
                log.warning("ignoring invalid %s value", _BUILD_SHA_ENV)
                return None
            return normalized

    try:
        probe_dir = Path(__file__).resolve().parent if repo_dir is None else repo_dir
    except (OSError, ValueError, RuntimeError):
        return None
    git_env = {k: v for k, v in environ.items() if not k.startswith("GIT_")}
    try:
        proc = subprocess.run(
            ["git", "-C", str(probe_dir), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=timeout_s,
            env=git_env,
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError, ValueError) as exc:
        log.debug("git build_sha probe failed for %s: %s", probe_dir, exc)
    else:
        if proc.returncode == 0:
            candidate = _normalize_build_sha(proc.stdout)
            if candidate is not None and _GIT_HEAD_HEX_RE.fullmatch(candidate):
                return candidate.lower()

    return _probe_git_dir_head(probe_dir)


_WITNESS_KEY_FILE_ENV = "SWARMLAB_WITNESS_KEY_FILE"
_WITNESS_KEY_MAX_BYTES = 256


def _load_witness_keypair(
    keypair: Ed25519KeyPair | None,
    key_path: Path | None,
) -> Ed25519KeyPair:
    """Return a configured Witness Ed25519 keypair or generate an ephemeral per-daemon key."""
    if keypair is not None and key_path is not None:
        raise ValueError("specify either witness_keypair or witness_key_path, not both")
    if keypair is not None:
        return keypair
    if key_path is None:
        return generate_keypair()
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(key_path, flags)
    except OSError as exc:
        raise ValueError(f"cannot open witness key file {key_path}: {exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"witness key file must be a regular file: {key_path}")
        if st.st_mode & 0o077:
            raise ValueError(f"witness key file must have mode 0600: {key_path}")
        if st.st_size > _WITNESS_KEY_MAX_BYTES:
            raise ValueError(f"witness key file exceeds {_WITNESS_KEY_MAX_BYTES} bytes: {key_path}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw = handle.read(_WITNESS_KEY_MAX_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) == 32:
        return keypair_from_seed(raw)
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"witness key file must be a 32-byte seed or 64-hex text: {key_path}"
        ) from exc
    if not _HEX64_RE.fullmatch(text.lower()):
        raise ValueError(f"witness key file must contain a 64-hex Ed25519 seed: {key_path}")
    return keypair_from_seed(bytes.fromhex(text))


class _Drive(BaseModel):
    is_root_device: bool = Field(strict=True)
    is_read_only: bool = Field(strict=True)


class _VMConfig(BaseModel):
    drives: list[_Drive]
    interfaces: list[object] = Field(alias="network-interfaces")


def _vm_isolation(vm: FirecrackerInteractiveSession) -> tuple[bool, int]:
    """Read the VMM's effective configuration before untrusted execution or teardown."""
    limit = 64 * 1024
    try:
        with contextlib.closing(_UnixHTTP(vm.run_dir / "api.sock")) as api:
            api.request("GET", "/vm/config")
            with api.getresponse() as response:
                if response.status != 200:
                    raise _HTTPError(502, "VM configuration unavailable")
                payload = response.read(limit + 1)
                if len(payload) > limit:
                    raise _HTTPError(502, "invalid VM configuration")
                config = _VMConfig.model_validate_json(payload)
    except (OSError, HTTPException) as exc:
        raise _HTTPError(502, "VM configuration unavailable") from exc
    except ValidationError as exc:
        raise _HTTPError(502, "invalid VM configuration") from exc
    roots = [drive for drive in config.drives if drive.is_root_device]
    if len(roots) != 1 or not roots[0].is_read_only or config.interfaces:
        raise _HTTPError(502, "unexpected VM isolation configuration")
    return roots[0].is_read_only, len(config.interfaces)


# Runs in the guest as the judge user. 444 is landlock_create_ruleset on every architecture,
# and flag 1 asks for the ABI version.
_COMMIT_GOLF_PROBE = """
import ctypes, json
libc = ctypes.CDLL(None, use_errno=True)
abi = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint(1))
try:
    with open("/sys/kernel/security/lsm") as handle:
        lsm = "landlock" in handle.read().strip().split(",")
except OSError:
    lsm = False
print(json.dumps({"landlock_abi": abi, "landlock_lsm": lsm}))
"""


class _CommitGolfGuest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    landlock_abi: int
    landlock_lsm: bool

    def problem(self) -> str | None:
        if self.landlock_abi < MIN_LANDLOCK_ABI:
            found = self.landlock_abi if self.landlock_abi > 0 else "no Landlock"
            return f"guest Landlock ABI must be >= {MIN_LANDLOCK_ABI}, measured {found}"
        if not self.landlock_lsm:
            return "/sys/kernel/security/lsm in the guest does not list landlock"
        return None


def _commit_golf_preflight(vm: FirecrackerInteractiveSession, timeout_s: int) -> int:
    """Refuse a guest that cannot run the commit.golf judge; return the remaining budget.

    A refusal is a worker error, never a verifier FAIL for the candidate.
    """
    start = time.monotonic()

    def remaining() -> int:
        budget = timeout_s - math.ceil(time.monotonic() - start)
        if budget < 1:
            raise _HTTPError(504, "commit.golf preflight: exhausted the timeout budget")
        return budget

    def probe(name: str, command: str, limit: int) -> CommandResult:
        prefix = f"commit.golf preflight: {name}"
        try:
            result = vm.exec(command, timeout_s=limit)
        except GuestTimeoutError as exc:
            raise _HTTPError(500, f"{prefix} probe timed out") from exc
        except GuestTransportError as exc:
            raise _HTTPError(500, f"{prefix} probe lost the guest") from exc
        if result.exit_code != 0:
            detail = "".join(c if c.isprintable() else " " for c in result.stderr[:200]).strip()
            message = f"{prefix} probe failed with exit code {result.exit_code}"
            raise _HTTPError(500, f"{message}: {detail}" if detail else message)
        return result

    result = probe(
        "Landlock", f"python3 -I -B -c {shlex.quote(_COMMIT_GOLF_PROBE)}", min(timeout_s, 30)
    )
    try:
        problem = _CommitGolfGuest.model_validate_json(result.stdout).problem()
    except ValidationError:
        problem = "Landlock probe returned invalid output"
    if problem is not None:
        raise _HTTPError(500, f"commit.golf preflight: {problem}")
    probe(
        "systemd user manager",
        "/usr/bin/systemd-run --user --wait --pipe -p PrivatePIDs=yes true",
        min(remaining(), 30),
    )
    return remaining()


class MirrorError(RuntimeError):
    """Raised when a local mirror or allowed git remote fails checkout or verification."""


class _Repo(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    repo_path: str | None = None
    repo_url: str | None = None
    base_sha: str | None = Field(default=None, pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
    vcpus: int = Field(default=2, ge=1, le=8)
    mem_mib: int = Field(default=2048, ge=128, le=32768)

    @model_validator(mode="after")
    def check_source(self) -> _Repo:
        if self.repo_path is not None and self.repo_url is not None:
            raise ValueError("select one source")
        if self.base_sha and not (self.repo_path or self.repo_url):
            raise ValueError("base commit requires a source")
        return self


class _PatchRejected(ValueError):
    pass


class _SeedRejected(ValueError):
    """Seed-specific validation failure, safe to classify without exporting input."""


class _Create(_Repo):
    allowed_paths: tuple[str, ...] = ()
    frozen_paths: tuple[str, ...] = ()
    seed_patch: str | None = None
    seed_patch_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_seed(self) -> _Create:
        if self.seed_patch and (
            not self.base_sha
            or "\x00" in self.seed_patch
            or not self.seed_patch.startswith(("diff --git ", "--- "))
        ):
            raise _SeedRejected("expected pinned git diff")
        digest = hashlib.sha256((self.seed_patch or "").encode()).hexdigest()
        if bool(self.seed_patch) != bool(self.seed_patch_sha256) or (
            self.seed_patch and digest != self.seed_patch_sha256
        ):
            raise _SeedRejected("seed digest mismatch")
        if (
            self.seed_patch
            and not inspect_unified_diff(self.seed_patch, self.allowed_paths, self.frozen_paths).ok
        ):
            raise _SeedRejected("invalid seed patch policy")
        return self

    work_mib: int = Field(default=512, ge=32, le=4096)
    use_snapshot: bool = True
    bridge_gateway: bool = False
    vsock_port: int = Field(default=18900, ge=1, le=65535)


class _PublicRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    fact_id: str
    attempt_public_id: str
    dvr_manifest_sha256: Digest | None = None


def _private_node_names(node: str, alias: str) -> list[str]:
    """Return the node name and its first label, without a form that the alias makes public."""
    name = node.strip(".")
    forms = [name]
    try:
        ipaddress.ip_address(name)
    except ValueError:
        forms.append(name.partition(".")[0])
    return [form for form in forms if form.casefold() != alias.casefold()]


def _fold_label(value: str) -> str:
    return value.casefold().replace("_", "-").replace(".", "-")


def _check_public_labels(
    node: str,
    alias: str,
    key_id: str,
    daemon_id: str,
    *private_ids: str,
    labels: tuple[str, ...] = (),
    dvr_manifest_sha256: str | None = None,
) -> None:
    # The alias declassifies only node names. Never exempt another private
    # identifier, even if it also matches that alias.
    private = [
        _fold_label(name) for name in (daemon_id, *private_ids, *_private_node_names(node, alias))
    ]
    for value in map(_fold_label, (alias, key_id, *labels)):
        if any(name in value for name in private):
            raise ValueError("private identifier in public label")
    # A short hex-like node name would match digests by chance, a daemon ID does not.
    if dvr_manifest_sha256 is not None and daemon_id.casefold() in dvr_manifest_sha256.casefold():
        raise ValueError("private identifier in public digest")


def _check_public_fields(
    alias: str, key_id: str, request: _PublicRequest, nonce: str, base_sha: str
) -> None:
    # Use v1 itself for both patterns and leak checks. These inert values only
    # fill not-yet-measured fields for validation; never sign this probe.
    PublicWitnessReceipt.model_validate(
        {
            "schema": PUBLIC_RECEIPT_SCHEMA_V1,
            "node_alias": alias,
            "key_id": key_id,
            **request.model_dump(),
            "request_nonce": nonce,
            "base_sha": base_sha,
            "patch_sha256": "0" * 64,
            "verify_cmd_sha256": "0" * 64,
            "issued_at": "2000-01-01T00:00:00Z",
            "outcome": "fail",
            "sealed_sandbox": False,
            # v1 also scans across the nonce/signature boundary.
            "signature_hex": "0" * 128,
        }
    )


@dataclass(frozen=True)
class _PublicSigner:
    alias: str
    key_id: str
    ring: PinnedKeyring


class _Verify(_Repo):
    public_receipt: _PublicRequest | None = None
    work_mib: int = Field(default=LEGACY_RUNNER_WORK_MIB, ge=32, le=4096)
    patch: str = Field(default="", max_length=1048576)
    verify_cmd: str = Field(min_length=1, max_length=65536)
    timeout_s: int = Field(default=120, ge=1, le=18000)
    request_nonce: str | None = Field(
        default=None, min_length=16, max_length=128, pattern=r"^[0-9a-zA-Z_-]+$"
    )
    problem_id: str | None = Field(default=None, min_length=1, max_length=256)
    metric_key: str | None = Field(default=None, min_length=1, max_length=256)
    parse_mode: Literal["json_stdout", "exit_code"] | None = None
    # Signed as given. A primary replay commits to its mutants, a mutant names its primary.
    hostile_set_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    hostile_parent_nonce: str | None = Field(
        default=None, min_length=16, max_length=128, pattern=r"^[0-9a-zA-Z_-]+$"
    )


def _stage_fp2(
    dest: Path,
    sha: str | None,
    command: str,
    *,
    requested_problem_id: str | None = None,
    hostile: bool = False,
) -> dict[str, str]:
    """Replace only a disposable verification checkout, before guest patch application.

    CPU packs share a mirror, so a Surface C command binds only for a hostile replay of
    the exact pack that the request names. Primary and screen commands never bind for
    hostile replays, and hostile commands never bind for primary or screen replays.
    """
    for problem_id, pack in FP2_PACKS.items():
        primary_or_screen = (
            not hostile
            and (requested_problem_id is None or requested_problem_id == problem_id)
            and (
                command == shlex.join(pack.verifier.command)
                or fp2_screen_command_allowed(problem_id, command)
            )
        )
        reviewed_hostile = (
            hostile
            and requested_problem_id == problem_id
            and fp2_hostile_command_allowed(problem_id, command)
        )
        if not (primary_or_screen or reviewed_hostile):
            continue
        if sha != BASE_SHA:
            raise ValueError("unreviewed FP2 base")
        mirror = dest.with_name("fp2")
        manifest = build_narrow_mirror(
            dest, mirror, base_sha=sha, budget=fp2_budget(pack.mirror_profile)
        )
        shutil.rmtree(dest)
        mirror.rename(dest)
        return {"mirror_tree_sha256": manifest.tree_sha256}
    return {}


class _Exec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cmd: str = Field(min_length=1, max_length=MAX_EXEC_CMD_CHARS)
    cwd: str = Field(default="/work/repo", min_length=1, max_length=4096)
    timeout_s: int = Field(default=120, ge=1, le=18000)


class _Think(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    phase: Literal["start", "end"]
    turn_seq: int = Field(ge=1, lt=1 << 53)
    lease_epoch: int = Field(ge=0, lt=1 << 53)
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    expected_wait_ms: int = Field(ge=0, le=3_600_000)


class _Gc(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dry_run: bool = True
    min_age_s: float = Field(default=DEFAULT_MIN_AGE_S, ge=60, allow_inf_nan=False)


def _guest_timed_out(result: CommandResult, timeout_s: int, host_wall_ms: float) -> bool:
    # vsock replies have no timeout bit. Fast exits with these codes are ordinary failures.
    elapsed = max(result.elapsed_ms, host_wall_ms)
    threshold_ms = max(0.0, timeout_s * 1000.0 - min(250.0, timeout_s * 100.0))
    return (result.exit_code in (124, 137) or result.exit_code < 0) and elapsed >= threshold_ms


class _HTTPError(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code


@dataclass
class _Slot:
    vm: FirecrackerInteractiveSession
    mem_mib: int
    work_mib: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    gpu: GpuLease | None = None
    touched: float = field(default_factory=time.monotonic)
    # Private memory and vmstate files a thawed jail keeps on the ramdisk until teardown.
    private_mib: int = 0

    @property
    def disk_mib(self) -> int:
        return self.work_mib + self.private_mib


class ResidentOnlyAdapter:
    """Teardown for real VMs. It cannot checkpoint, so it is only valid without an engine."""

    def idle_barrier(self, vm: FirecrackerInteractiveSession) -> bool:
        return False

    def pause(self, vm: FirecrackerInteractiveSession) -> None:
        raise NotImplementedError("no checkpoint adapter configured")

    def seal(self, vm: FirecrackerInteractiveSession, epoch: int) -> Image:
        raise NotImplementedError("no checkpoint adapter configured")

    def resume(self, vm: FirecrackerInteractiveSession) -> None:
        raise NotImplementedError("no checkpoint adapter configured")

    def new_jail(self, template: FirecrackerInteractiveSession) -> FirecrackerInteractiveSession:
        raise NotImplementedError("no checkpoint adapter configured")

    def load_paused(self, vm: FirecrackerInteractiveSession, image: Image) -> None:
        raise NotImplementedError("no checkpoint adapter configured")

    def resume_ready(self, vm: FirecrackerInteractiveSession) -> GuestReadiness:
        raise NotImplementedError("no checkpoint adapter configured")

    def teardown(self, vm: FirecrackerInteractiveSession) -> bool:
        if not vm.closed:
            vm.close()
            return vm.teardown_clean
        if vm.teardown_clean:
            return True
        # Retry the kill, but leave further polling to the next sweep, not an IO worker.
        return vm.cgroup_dir is not None and reclaim_vm(
            vm.cgroup_root, vm.parent_cgroup, vm.vm_id, timeout=0.0
        )


@dataclass(frozen=True)
class HibernationDeps:
    """Injected runtime for hibernation. Sessions can only sleep when ``engine`` is set."""

    engine: CheckpointEngine | None = None
    adapter: GuestAdapter[FirecrackerInteractiveSession] | None = None
    sampler: PressureSampler | None = None
    sink: EventSink | None = None
    now_ms: Callable[[], int] = monotonic_ms
    nvme_root: Path | None = None
    guest_checkpoint_ready: bool = True

    def __post_init__(self) -> None:
        if self.engine is not None and self.adapter is None:
            raise ValueError("a checkpoint engine requires a guest adapter")


_HIBERNATION_MANIFEST_MAX_BYTES = 65536
_CHECKPOINT_KEY_BYTES = 32
_MIN_SESSION_MEM_MIB = 128
_MIN_SESSION_WORK_MIB = 32
_CHECKPOINT_SCRATCH_BYTES = 65536
# Tries to commit a reservation against store usage that did not change since it was read.
_ACCOUNTING_ATTEMPTS = 8
_HIBERNATION_MANIFEST_KEYS = frozenset(
    {
        "kernel",
        "rootfs",
        "firecracker",
        "firecracker_version",
        "agent_version",
        "privileged_reseed_helper",
    }
)


@dataclass(frozen=True)
class HibernationRuntimeConfig:
    """Production opt-in config for Firecracker hibernation runtime wiring."""

    checkpoint_root: Path
    manifest: Manifest
    sleep_slots: int
    logical_limit: int | None = None
    checkpoint_required: bool = True
    checkpoint_capacity_mib: int | None = None
    store_limits: Limits | None = None
    sampler: PressureSampler | None = None
    sink: EventSink | None = None
    now_ms: Callable[[], int] = monotonic_ms
    base_config: HibernationConfig | None = None
    guest_capability_check: Callable[[FirecrackerSnapshotPool, Manifest], bool] | None = None


def _hash_pinned_artifact(path: Path, label: str) -> str:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"hibernation {label} path must be absolute without '..'")
    if path.is_symlink():
        raise ValueError(f"hibernation {label} must not be a symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"hibernation {label} unavailable") from exc
    if resolved != path:
        raise ValueError(f"hibernation {label} path must be canonical")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(f"hibernation {label} unreadable") from exc
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid not in (0, os.geteuid())
            or bool(st.st_mode & 0o022)
        ):
            raise ValueError(f"hibernation {label} has untrusted ownership or mode")
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            while chunk := stream.read(_COPY_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def load_hibernation_manifest(path: Path) -> Manifest:
    """Load and validate a pinned hibernation build manifest from disk."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("hibernation manifest path must be absolute without '..'")
    if path.resolve() != path:
        raise ValueError("hibernation manifest must not be a symlink")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError("hibernation manifest unreadable") from exc
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid not in (0, os.geteuid())
            or bool(st.st_mode & 0o022)
        ):
            raise ValueError("hibernation manifest has untrusted ownership or mode")
        if st.st_size <= 0 or st.st_size > _HIBERNATION_MANIFEST_MAX_BYTES:
            raise ValueError("hibernation manifest size out of bounds")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read(_HIBERNATION_MANIFEST_MAX_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _HIBERNATION_MANIFEST_MAX_BYTES:
        raise ValueError("hibernation manifest size out of bounds")
    try:
        parsed: object = _sandbox_bounds.loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("hibernation manifest is not valid JSON") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError("hibernation manifest must be a JSON object")
    data = cast(Mapping[object, object], parsed)
    if set(data) != set(_HIBERNATION_MANIFEST_KEYS):
        raise ValueError("hibernation manifest keys must match pinned schema")
    values: dict[str, str] = {}
    for key in _HIBERNATION_MANIFEST_KEYS:
        raw_val = data[key]
        if type(raw_val) is not str:
            raise ValueError(f"hibernation manifest {key} must be a string")
        values[key] = raw_val
    return Manifest(
        kernel=values["kernel"],
        rootfs=values["rootfs"],
        firecracker=values["firecracker"],
        firecracker_version=values["firecracker_version"],
        agent_version=values["agent_version"],
        privileged_reseed_helper=values["privileged_reseed_helper"],
    )


def validate_hibernation_manifest(manifest: Manifest, *, pool: FirecrackerSnapshotPool) -> None:
    """Fail closed unless manifest pins helper and matches the jailed Firecracker pool."""
    for name, value in (
        ("kernel", manifest.kernel),
        ("rootfs", manifest.rootfs),
        ("firecracker", manifest.firecracker),
        ("privileged_reseed_helper", manifest.privileged_reseed_helper),
    ):
        if type(value) is not str or not _HEX64_RE.fullmatch(value):
            raise ValueError(f"hibernation manifest requires pinned 64-hex {name}")
    for name, value in (
        ("firecracker_version", manifest.firecracker_version),
        ("agent_version", manifest.agent_version),
    ):
        if type(value) is not str or not value or value != value.strip() or not value.isprintable():
            raise ValueError(f"hibernation manifest requires valid {name}")
    if (
        pool.jailer is None
        or not pool.jailer.is_file()
        or not os.access(pool.jailer, os.X_OK)
        or pool.has_custom_launcher
    ):
        raise ValueError("checkpoint hibernation requires jailed Firecracker backend")
    for label, artifact_path, expected in (
        ("kernel", pool.kernel, manifest.kernel),
        ("rootfs", pool.rootfs, manifest.rootfs),
        ("firecracker", pool.firecracker, manifest.firecracker),
    ):
        actual = _hash_pinned_artifact(artifact_path, label)
        if not hmac.compare_digest(actual, expected):
            raise ValueError(f"hibernation {label} digest mismatch against pinned manifest")


def _ceil_mib(num_bytes: int) -> int:
    return (num_bytes + (1 << 20) - 1) >> 20 if num_bytes > 0 else 0


def _projected_capture_bytes(mem_mib: int, work_mib: int) -> int:
    # Full capture = guest RAM + work disk + 8 MiB vmstate ceiling + 8 MiB manifest/staging
    # overhead + 4 KiB per 4 MiB ext4/tmpfs metadata block slack.
    data = (mem_mib + work_mib) << 20
    return data + (16 << 20) + 8192 + (data // (4 << 20)) * 4096


def _store_usable_capacity(capacity: int, scratch: int = _CHECKPOINT_SCRATCH_BYTES) -> int:
    return min((capacity * 4 // 5) - scratch, (7 * capacity) // 10)


def _default_checkpoint_limits(
    *,
    sleep_slots: int,
    max_mem_mib: int,
    checkpoint_capacity_mib: int | None,
) -> Limits:
    per_memory = max_mem_mib << 20
    per_disk = max(512 << 20, per_memory)
    per_attempt = _projected_capture_bytes(max_mem_mib, per_disk >> 20)
    scratch = _CHECKPOINT_SCRATCH_BYTES
    if checkpoint_capacity_mib is not None:
        if type(checkpoint_capacity_mib) is not int or checkpoint_capacity_mib < 1:
            raise ValueError("checkpoint_capacity_mib must be a positive integer")
        total_cap = checkpoint_capacity_mib << 20
        usable = _store_usable_capacity(total_cap, scratch)
        if usable <= 0:
            raise ValueError("checkpoint_capacity_mib is too small for store admission ceiling")
        per_memory = min(per_memory, usable)
        per_disk = min(per_disk, usable)
        attempt_cap = min(usable, per_attempt * 2)
    else:
        # Size default store so the 70% admission ceiling covers sleep_slots full images
        # plus one retained/staging generation and scratch overhead.
        required_usable = per_attempt * (max(1, sleep_slots) + 1)
        cap_for_70 = (required_usable * 10 + 6) // 7
        cap_for_80 = ((required_usable + scratch) * 5 + 3) // 4
        total_cap = max(cap_for_70, cap_for_80)
        usable = _store_usable_capacity(total_cap, scratch)
        attempt_cap = min(usable, per_attempt * 2)
    return Limits(
        capacity=total_cap,
        attempt=max(1, attempt_cap),
        tenant=total_cap,
        memory=max(1, per_memory),
        disk=max(1, per_disk),
        scratch=scratch,
    )


def _verify_guest_checkpoint_capability(
    pool: FirecrackerSnapshotPool,
    manifest: Manifest,
    *,
    max_mem_mib: int,
    probe: Callable[[FirecrackerSnapshotPool, Manifest], bool] | None,
) -> bool:
    """Verify guest control-channel quiesce readiness before serving.

    Preserves the nonce-bound privileged CRNG reseed barrier on thaw; this probe only
    checks the pinned layout and nonce-bound port-5001 idle barrier on an isolated jail.
    """
    if probe is not None:
        try:
            return probe(pool, manifest) is True
        except Exception:
            return False
    canary_mem = max(_MIN_SESSION_MEM_MIB, min(256, max_mem_mib))
    vm: FirecrackerInteractiveSession | None = None
    try:
        vm = pool.create(
            vcpus=1,
            mem_mib=canary_mem,
            work_mib=_MIN_SESSION_WORK_MIB,
            use_snapshot=True,
        )
        adapter = FirecrackerHibernationAdapter(
            manifest,
            lambda guest: Admission(True, guest is vm, guest.has_gateway, False, False),
            pool.allocate_private_restore,
            GuestReadiness,
        )
        return adapter.idle_barrier(vm) is True
    except Exception:
        return False
    finally:
        if vm is not None:
            vm.close()
            if vm.teardown_clean is not True:
                raise RuntimeError("unresolved checkpoint canary jail")


def _validate_logical_limit(runtime: HibernationRuntimeConfig, max_sessions: int) -> int | None:
    """Return the configured cap. It must cover every active slot and fit active plus sleep."""
    if type(runtime.sleep_slots) is not int or runtime.sleep_slots < 1:
        raise ValueError("sleep_slots must be an integer >= 1")
    limit = runtime.logical_limit
    if limit is None and runtime.base_config is not None:
        limit = runtime.base_config.max_logical_sessions
    upper = max_sessions + runtime.sleep_slots
    if limit is not None and (type(limit) is not int or not max_sessions <= limit <= upper):
        raise ValueError(f"logical_limit must be an integer within {max_sessions}..{upper}")
    return limit


def _checkpoint_store_key(root: Path, *, store_empty: bool) -> bytes:
    """Load or create the random ledger key. Call only under the worker namespace lock.

    The key sits beside the store, on the same tmpfs, so both survive a worker restart and
    both vanish on reboot. It is independent of the worker token, which may rotate.
    """
    path = root.parent / f".{root.name}.key"
    if not os.path.lexists(path):
        if not store_empty:
            raise ValueError("checkpoint store key is missing for an existing store")
        _sandbox_bounds.publish(
            path, os.urandom(_CHECKPOINT_KEY_BYTES), 0o600, durable=True, root=root.parent
        )
    try:
        fd = _sandbox_bounds.open_file(path, root=root.parent)
    except OSError as exc:
        raise ValueError("checkpoint store key is unreadable") from exc
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.geteuid()
            or stat.S_IMODE(st.st_mode) != 0o600
            or st.st_nlink != 1
            or st.st_size != _CHECKPOINT_KEY_BYTES
        ):
            raise ValueError("checkpoint store key has an untrusted owner, mode or size")
        return _sandbox_bounds.read_fd(fd, _CHECKPOINT_KEY_BYTES)
    finally:
        os.close(fd)


def build_hibernation_runtime(
    runtime: HibernationRuntimeConfig,
    *,
    pool: FirecrackerSnapshotPool,
    max_sessions: int,
    max_mem_mib: int,
    idle_seconds: float,
    exclusive_verify: bool = False,
    ticket_enforcer: TicketEnforcer | None = None,
    thin_config: tuple[ThinPoolConfig, int] | None = None,
    gpu_pool: GpuSlotPool | None = None,
    controller_ref: Callable[[], HibernationController[FirecrackerInteractiveSession] | None],
    reserved_disk_bytes: Callable[[], int] | None = None,
) -> tuple[HibernationConfig, HibernationDeps]:
    """Build validated checkpoint engine, Firecracker guest adapter, and hibernation config."""
    if exclusive_verify or ticket_enforcer is not None:
        raise ValueError("hibernation cannot be enabled on a witness or ticketed worker")
    if thin_config is not None:
        raise ValueError("checkpoint hibernation cannot be enabled on a thin-disk worker")
    if gpu_pool is not None:
        raise ValueError("checkpoint hibernation cannot be required on a GPU worker")
    logical_limit = _validate_logical_limit(runtime, max_sessions)
    validate_hibernation_manifest(runtime.manifest, pool=pool)

    root = runtime.checkpoint_root
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("checkpoint_root must be an absolute path without '..'")
    try:
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise ValueError("checkpoint_root must be an existing private directory") from exc
    if resolved_root != root:
        raise ValueError("checkpoint_root must not traverse symlinks")
    if resolved_root == pool.ramdisk.resolve():
        raise ValueError("checkpoint_root must be a dedicated private directory, not ramdisk root")
    root_stat = root.lstat()
    if (
        not stat.S_ISDIR(root_stat.st_mode)
        or root_stat.st_uid != os.geteuid()
        or bool(root_stat.st_mode & 0o077)
    ):
        raise ValueError("checkpoint_root must be owned by worker user with mode 0700")

    if root.parent != pool.ramdisk or not re.fullmatch(r"checkpoints(?:-[a-z0-9_]+)?", root.name):
        raise ValueError("use a dedicated checkpoints directory directly under the locked ramdisk")
    if root_stat.st_dev != pool.ramdisk.stat().st_dev:
        raise ValueError("checkpoint root must share the jail tmpfs")
    if not is_memory_backed_fs(pool.ramdisk, tmpfs_only=True):
        raise ValueError("Firecracker jails require tmpfs")
    limits = runtime.store_limits or _default_checkpoint_limits(
        sleep_slots=runtime.sleep_slots,
        max_mem_mib=max_mem_mib,
        checkpoint_capacity_mib=runtime.checkpoint_capacity_mib,
    )
    if runtime.store_limits is not None and runtime.checkpoint_capacity_mib is not None:
        raise ValueError("ambiguous checkpoint capacity limits")
    if runtime.checkpoint_required:
        usable = _store_usable_capacity(limits.capacity, limits.scratch)
        full_image = _projected_capture_bytes(
            min(max_mem_mib, limits.memory >> 20, _sandbox_bounds.MAX_FILE_BYTES >> 20),
            min(4096, limits.disk >> 20),
        )
        if (
            min(usable, limits.tenant) < full_image * (runtime.sleep_slots + 1)
            or limits.attempt < 2 * full_image
            or limits.memory < (_MIN_SESSION_MEM_MIB << 20)
            or limits.disk < (_MIN_SESSION_WORK_MIB << 20)
        ):
            raise ValueError("checkpoint store capacity infeasible for required hibernation")
    initialize = not any(_sandbox_bounds.entries(root))
    store_key = _checkpoint_store_key(root, store_empty=initialize)
    store = SnapshotStore(
        root,
        limits,
        store_key,
        verify_volatile=lambda path: is_memory_backed_fs(path, tmpfs_only=True),
        initialize=initialize,
    )
    engine = LocalCheckpointEngine(store)

    def admission(vm: FirecrackerInteractiveSession) -> Admission:
        controller = controller_ref()
        idle = controller is not None and controller.is_vm_idle(vm)
        return Admission(
            interactive_cpu=(
                gpu_pool is None and not vm.thin_work and vm.pinned_cpu is None and not vm.stage_mib
            ),
            idle=idle,
            networked=bool(vm.has_gateway),
            ticketed=ticket_enforcer is not None,
            witness=exclusive_verify or vm.pinned_cpu is not None or bool(vm.stage_mib),
        )

    adapter: GuestAdapter[FirecrackerInteractiveSession] = FirecrackerHibernationAdapter(
        runtime.manifest,
        admission,
        pool.allocate_private_restore,
        GuestReadiness,
    )
    sampler = runtime.sampler or make_host_sampler(
        pool.ramdisk, reserved_disk_bytes=reserved_disk_bytes
    )
    if runtime.checkpoint_required:
        try:
            probe = sampler(runtime.now_ms())
        except Exception as exc:
            raise ValueError("hibernation pressure sampler unavailable") from exc
        if probe.stale_or_missing_psi:
            raise ValueError("hibernation pressure sampler reported missing PSI telemetry")
    guest_ready = _verify_guest_checkpoint_capability(
        pool,
        runtime.manifest,
        max_mem_mib=max_mem_mib,
        probe=runtime.guest_capability_check,
    )
    if runtime.checkpoint_required and not guest_ready:
        raise ValueError("guest checkpoint capability unverified")

    base = runtime.base_config or HibernationConfig()
    if base.nvme_tier is not None or base.io_workers > 2:
        raise ValueError("only RAM checkpoints and at most two IO workers are supported")
    config = replace(
        base,
        max_hibernated_session_slots=runtime.sleep_slots if guest_ready else 0,
        max_logical_sessions=logical_limit if guest_ready else max_sessions,
        idle_ttl_ms=max(1, int(idle_seconds * 1000)),
    )
    deps = HibernationDeps(
        engine=engine,
        adapter=adapter,
        sampler=sampler,
        sink=runtime.sink,
        now_ms=runtime.now_ms,
        nvme_root=None,
        guest_checkpoint_ready=guest_ready,
    )
    return config, deps


class _Server(ThreadingHTTPServer):
    # Join request handlers before closing the session registry.
    daemon_threads = False

    def __init__(
        self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], limit: int
    ) -> None:
        self.clients = threading.BoundedSemaphore(limit)
        super().__init__(address, handler)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        if not self.clients.acquire(False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.clients.release()
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.clients.release()


def _validate_token(token: object) -> bytes:
    if not isinstance(token, str):
        raise ValueError(f"worker token must be at least {MIN_WORKER_TOKEN_BYTES} bytes")
    encoded = token.encode("utf-8")
    if len(encoded) < MIN_WORKER_TOKEN_BYTES or not token.strip():
        raise ValueError(f"worker token must be at least {MIN_WORKER_TOKEN_BYTES} bytes")
    return encoded


def _read_meminfo_mib() -> tuple[int, int]:
    text = Path("/proc/meminfo").read_text(encoding="utf-8")
    total_m = re.search(r"^MemTotal:\s+(\d+) kB", text, re.MULTILINE)
    avail_m = re.search(r"^MemAvailable:\s+(\d+) kB", text, re.MULTILINE)
    total_mib = int(total_m[1]) // 1024 if total_m else 0
    avail_mib = int(avail_m[1]) // 1024 if avail_m else 0
    return total_mib, avail_mib


def _read_cgroup_dir_mem_mib(cg_dir: Path) -> tuple[int, int] | None:
    """Return (limit_mib, headroom_mib) if cg_dir has a finite memory.max, else None."""
    if cg_dir.is_symlink() or not cg_dir.is_dir():
        return None
    max_file = cg_dir / "memory.max"
    if max_file.is_symlink():
        return None
    try:
        raw_max = max_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if raw_max == "max" or not raw_max.isdigit():
        return None
    max_bytes = int(raw_max)
    limit_mib = max_bytes >> 20
    cur_file = cg_dir / "memory.current"
    if cur_file.is_symlink():
        return limit_mib, 0
    try:
        raw_cur = cur_file.read_text(encoding="utf-8").strip()
    except OSError:
        return limit_mib, 0
    if not raw_cur.isdigit():
        return limit_mib, 0
    cur_bytes = int(raw_cur)
    headroom_mib = max(0, (max_bytes - cur_bytes) >> 20)
    return limit_mib, headroom_mib


def _read_cgroup_mem_mib(
    *,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    parent_cgroup: str | None = None,
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
) -> tuple[int | None, int | None]:
    """Walk all ancestor cgroups for daemon and VM parent; return (min_limit_mib, min_headroom_mib)."""
    cg_root = cgroup_root.resolve() if cgroup_root.exists() else cgroup_root
    start_dirs: list[Path] = []
    try:
        cg_text = proc_cgroup_path.read_text(encoding="utf-8")
    except OSError:
        cg_text = ""
    for line in cg_text.splitlines():
        if line.startswith("0::"):
            cg_rel = line[3:].strip().lstrip("/")
            if cg_rel:
                rel_path = Path(cg_rel)
                if ".." not in rel_path.parts:
                    start_dirs.append(cg_root / rel_path)
            else:
                start_dirs.append(cg_root)
            break
    if parent_cgroup and "/" not in parent_cgroup and parent_cgroup not in (".", ".."):
        start_dirs.append(cg_root / parent_cgroup)

    visited: set[Path] = set()
    min_limit: int | None = None
    min_headroom: int | None = None
    for start_dir in start_dirs:
        cur = start_dir
        while cur == cg_root or cur.is_relative_to(cg_root):
            if cur not in visited:
                visited.add(cur)
                pair = _read_cgroup_dir_mem_mib(cur)
                if pair is not None:
                    lim, head = pair
                    min_limit = lim if min_limit is None else min(min_limit, lim)
                    min_headroom = head if min_headroom is None else min(min_headroom, head)
            if cur == cg_root or cur == cur.parent:
                break
            cur = cur.parent
    return min_limit, min_headroom


def _is_memory_backed_fs(path: Path) -> bool:
    return is_memory_backed_fs(path)


def _statvfs_bytes(path: Path) -> tuple[int, int]:
    st = os.statvfs(path)
    return st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize


def _statvfs_mib(path: Path) -> tuple[int, int]:
    st = os.statvfs(path)
    total_mib = (st.f_blocks * st.f_frsize) >> 20
    free_mib = (st.f_bavail * st.f_frsize) >> 20
    return total_mib, free_mib


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root_dir, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            entry = Path(root_dir) / name
            with contextlib.suppress(OSError):
                st = os.lstat(entry)
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
    return total


def _trusted_uids() -> set[int]:
    euid = os.geteuid()
    return {0} if euid == 0 else {0, euid}


def _copy_git_dir_from_fd(
    src_dir_fd: int,
    dst_dir: Path,
    *,
    allowed_uids: set[int],
    max_bytes: int,
    max_files: int = 65536,
    validate_only: bool = False,
) -> int:
    """Validate via dir_fd + O_NOFOLLOW, optionally copying into a private staging tree."""
    total_bytes = 0
    total_files = 0

    def walk_copy(cur_fd: int, target_dir: Path, *, rel_parts: tuple[str, ...]) -> None:
        nonlocal total_bytes, total_files
        if not validate_only:
            target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            entries_ctx = os.scandir(cur_fd)
        except OSError as exc:
            raise MirrorError("failed to read pinned mirror directory") from exc
        with entries_ctx as entries:
            it = iter(entries)
            while True:
                try:
                    entry = next(it)
                except StopIteration:
                    break
                except OSError as exc:
                    raise MirrorError("failed to read pinned mirror directory") from exc
                name = entry.name
                if name in (".", ".."):
                    continue
                if not rel_parts and name == "hooks":
                    continue
                if not rel_parts and name == ".git":
                    raise ValueError("mirror .git gitfile is not permitted")
                if name == "commondir":
                    raise ValueError("mirror commondir is not permitted")
                if (
                    len(rel_parts) >= 2
                    and rel_parts[-2:] == ("objects", "info")
                    and name in ("alternates", "http-alternates")
                ):
                    raise ValueError("mirror alternates are not permitted")
                total_files += 1
                if total_files > max_files:
                    raise MirrorError("mirror exceeds staging file count budget")
                # Probe whether child is directory or regular file strictly via dir_fd + O_NOFOLLOW.
                try:
                    child_fd = os.open(
                        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=cur_fd
                    )
                except OSError as exc:
                    raise MirrorError("mirror contains symlink or unreadable entry") from exc
                try:
                    st = os.fstat(child_fd)
                    if st.st_uid not in allowed_uids:
                        raise ValueError("mirror descendant owner not permitted")
                    if (st.st_mode & 0o022) != 0:
                        raise ValueError("mirror descendant permissions too permissive")
                    if stat.S_ISDIR(st.st_mode):
                        walk_copy(child_fd, target_dir / name, rel_parts=(*rel_parts, name))
                    elif stat.S_ISREG(st.st_mode):
                        if total_bytes + st.st_size > max_bytes:
                            raise MirrorError("mirror exceeds staging disk budget")
                        if validate_only:
                            total_bytes += st.st_size
                            continue
                        dst_file = target_dir / name
                        dst_fd = os.open(
                            dst_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                        )
                        try:
                            while True:
                                chunk = os.read(child_fd, _COPY_CHUNK_BYTES)
                                if not chunk:
                                    break
                                total_bytes += len(chunk)
                                if total_bytes > max_bytes:
                                    raise MirrorError("mirror exceeds staging disk budget")
                                view = memoryview(chunk)
                                written = 0
                                while written < len(view):
                                    n = os.write(dst_fd, view[written:])
                                    if n <= 0:
                                        raise OSError("short write staging mirror")
                                    written += n
                            os.fchmod(dst_fd, 0o400)
                        except BaseException:
                            os.close(dst_fd)
                            with contextlib.suppress(OSError):
                                dst_file.unlink()
                            raise
                        os.close(dst_fd)
                    else:
                        raise ValueError("mirror contains non-regular file")
                finally:
                    os.close(child_fd)

    # If the mirror is a non-bare working tree containing .git/, stage only .git/.
    git_sub_fd: int | None = None
    try:
        git_sub_fd = os.open(
            ".git", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=src_dir_fd
        )
    except FileNotFoundError:
        git_sub_fd = None
    except OSError as exc:
        raise ValueError("mirror .git entry must be a directory") from exc

    if git_sub_fd is not None:
        try:
            st = os.fstat(git_sub_fd)
            if st.st_uid not in allowed_uids:
                raise ValueError("mirror .git owner not permitted")
            if (st.st_mode & 0o022) != 0:
                raise ValueError("mirror .git permissions too permissive")
            walk_copy(git_sub_fd, dst_dir, rel_parts=())
        finally:
            os.close(git_sub_fd)
    else:
        walk_copy(src_dir_fd, dst_dir, rel_parts=())
    return total_bytes


def _cpu_list(raw: str) -> set[int]:
    result: set[int] = set()
    for part in raw.strip().split(","):
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", part):
            raise ValueError("invalid CPU list")
        lo, _, hi = part.partition("-")
        if int(hi or lo) < int(lo):
            raise ValueError("invalid CPU range")
        result.update(range(int(lo), int(hi or lo) + 1))
    return result


def _witness_cores(count: int, root: Path = Path("/sys/devices/system/cpu")) -> list[list[int]]:
    online = _cpu_list((root / "online").read_text())
    groups = {
        cpu: _cpu_list((root / f"cpu{cpu}/topology/thread_siblings_list").read_text())
        for cpu in online
    }
    for cpu, group in groups.items():
        if cpu not in group or any(groups.get(peer) != group for peer in group):
            raise ValueError("inconsistent SMT topology")
    allowed = os.sched_getaffinity(0)
    cores = [
        sorted(group)
        for cpu, group in sorted(groups.items())
        if cpu == min(group) and group <= allowed
    ]
    if count < 1 or len(cores) <= count:
        raise ValueError("insufficient physical cores for verify slots plus host")
    return cores[: count + 1]


_BaseKey = tuple[str, str, int]
_MAX_REPO_BASES = 8


@dataclass
class _Flight:
    result: Future[int] = field(default_factory=Future[int])
    pins: int = 0
    retiring: threading.Event | None = None


def _validate_inventory(
    hardware: str, tags: tuple[str, ...], gpu_pool: GpuSlotPool | None, minimum: int
) -> None:
    for label in (hardware, *tags):
        if type(label) is not str or not label.isprintable() or not label.strip():
            raise ValueError("invalid --hardware or --worker-tag")
        if label != label.strip():
            raise ValueError("unexpected whitespace in --hardware or --worker-tag")
    if type(minimum) is not int or minimum < 0:
        raise ValueError("invalid --gpu-min-vram-mib")
    if gpu_pool is None:
        if minimum or hardware.startswith("gpu_"):
            raise ValueError("GPU hardware and VRAM constraints require a configured GPU pool")
    elif hardware == "cpu_firecracker":
        raise ValueError("GPU pool requires explicit GPU --hardware")
    elif not gpu_pool.supports_vram(minimum):
        raise ValueError("no configured GPU meets --gpu-min-vram-mib")


class ClusterWorkerDaemon:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18910,
        *,
        token: str,
        allow_insecure_wildcard: bool = False,
        pool: FirecrackerSnapshotPool | None = None,
        backend: FirecrackerBackend | None = None,
        repo_root: Path = Path("/srv/persist/repos"),
        allowed_repo_urls: tuple[str, ...] = (),
        max_sessions: int = 4,
        max_mem_mib: int = 8192,
        max_timeout_s: int = 1800,
        stage_mib: int = 0,
        hardware: str = "cpu_firecracker",
        tags: tuple[str, ...] = (),
        gpu_pool: GpuSlotPool | None = None,
        gpu_min_vram_mib: int = 0,
        idle_seconds: float = 600,
        patch_paths: tuple[str, ...] = DEFAULT_ALLOWED_PATHS,
        frozen_paths: tuple[str, ...] = DEFAULT_FROZEN_PATHS,
        min_host_free_mem_mib: int = 1024,
        min_ramdisk_free_mib: int = 512,
        mem_overhead_mib: int = 256,
        max_mem_budget_mib: int | None = None,
        max_staging_mib: int = 256,
        max_staging_files: int = 65536,
        enforce_staging_mount: bool | None = None,
        sweep_on_start: bool = True,
        thin_config: tuple[ThinPoolConfig, int] | None = None,
        runner_supports_work_mib: bool = False,
        ticket_enforcer: TicketEnforcer | None = None,
        jailed_verify: bool = False,
        exclusive_verify: bool = False,
        verify_slots: int | None = None,
        build_sha: str | None = None,
        enable_pmu: bool = False,
        hibernation_config: HibernationConfig | None = None,
        hibernation_deps: HibernationDeps | None = None,
        hibernation_runtime: HibernationRuntimeConfig | None = None,
        node: str | None = None,
        witness_keypair: Ed25519KeyPair | None = None,
        witness_key_path: Path | None = None,
        witness_node_alias: str | None = None,
        witness_key_id: str | None = None,
    ) -> None:
        if type(max_mem_mib) is not int or not 128 <= max_mem_mib <= 32768:
            raise ValueError("invalid --max-mem-mib")
        if type(max_timeout_s) is not int or not 1 <= max_timeout_s <= 18000:
            raise ValueError("invalid --max-timeout-s")
        if type(stage_mib) is not int or (
            stage_mib and not (jailed_verify and 32 <= stage_mib <= 65536)
        ):
            raise ValueError("--stage-mib requires --jailed-verify and 32..65536 MiB")
        self.max_mem_mib = max_mem_mib
        self.max_timeout_s = max_timeout_s
        self.stage_mib = stage_mib
        if jailed_verify and ticket_enforcer is not None:
            raise ValueError("--jailed-verify cannot be combined with --require-ticket")
        if hibernation_runtime is not None and hibernation_deps is not None:
            raise ValueError("hibernation_runtime cannot be combined with hibernation_deps")
        if (hibernation_config is not None or hibernation_runtime is not None) and (
            exclusive_verify or ticket_enforcer is not None
        ):
            raise ValueError("hibernation cannot be enabled on a witness or ticketed worker")
        if hibernation_config is None and hibernation_deps is not None:
            raise ValueError("hibernation_deps requires hibernation_config")
        if (
            hibernation_deps is not None
            and hibernation_deps.engine is not None
            and thin_config is not None
        ):
            raise ValueError("checkpoint hibernation cannot be enabled on a thin-disk worker")
        ip = ipaddress.IPv4Address(host)
        private = ip.is_loopback or any(
            ip in ipaddress.IPv4Network(net)
            for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
        )
        if not private and not (ip.is_unspecified and allow_insecure_wildcard):
            raise ValueError("bind to private IPv4 or loopback")
        self.token = _validate_token(token)
        # One bearer token is one tenant. Derive it from the credential, never from a request.
        self._tenant = hashlib.sha256(b"swarmlab-tenant\0" + self.token).hexdigest()[:32]
        if max_sessions < 1 or idle_seconds <= 0:
            raise ValueError("invalid worker limits")
        if (
            min_host_free_mem_mib < 0
            or min_ramdisk_free_mib < 0
            or mem_overhead_mib < 0
            or max_staging_mib < 1
            or max_staging_files < 1
            or (max_mem_budget_mib is not None and max_mem_budget_mib < 1)
        ):
            raise ValueError("invalid resource headroom limits")
        for url in allowed_repo_urls:
            parts = urlsplit(url)
            if (
                parts.scheme != "https"
                or not parts.hostname
                or parts.username
                or parts.password
                or parts.query
                or parts.fragment
            ):
                raise ValueError("repo allowlist requires credential-free HTTPS URLs")
        self.pool = pool or FirecrackerSnapshotPool()
        if stage_mib > 0 and self.pool.jailer is None:
            raise ValueError("stage disk requires a jailer")
        if backend is None:
            self.backend = FirecrackerBackend(
                kernel_path=self.pool.kernel,
                kernel_sha256=self.pool.kernel_sha256,
                rootfs_path=self.pool.rootfs,
                artifact_cache=self.pool.artifact_cache,
            )
        elif not backend.uses_custom_artifact_cache:
            self.backend = replace(backend, artifact_cache=self.pool.artifact_cache)
        else:
            self.backend = backend
        self.repo_root = repo_root.resolve()
        self.urls = frozenset(allowed_repo_urls)
        self.patch_paths = patch_paths
        self.frozen_paths = frozen_paths
        self.node = node.strip() if node is not None and node.strip() else socket.gethostname()
        # Per-process identity so clients can prove two URLs are distinct daemons.
        self.daemon_id = uuid.uuid4().hex
        self._witness_keypair = _load_witness_keypair(witness_keypair, witness_key_path)
        self._public_signer: _PublicSigner | None = None
        if witness_node_alias is not None or witness_key_id is not None:
            if witness_key_path is None or witness_node_alias is None or witness_key_id is None:
                raise ValueError("public receipts require witness key file, node alias and key ID")
            try:
                _check_public_labels(self.node, witness_node_alias, witness_key_id, self.daemon_id)
                _check_public_fields(
                    witness_node_alias,
                    witness_key_id,
                    _PublicRequest(fact_id="probe", attempt_public_id="0" * 12),
                    "0" * 16,
                    "0" * 40,
                )
                pin = PinnedPublicKey(
                    key_id=witness_key_id,
                    public_key_hex=self._witness_keypair.public_key_hex,
                    status="active",
                )
            except ValueError:
                raise ValueError("invalid public Witness identity") from None
            self._public_signer = _PublicSigner(
                witness_node_alias, witness_key_id, PinnedKeyring(keys=(pin,))
            )
        self.build_sha: str | None = (
            _validate_build_sha(build_sha) if build_sha is not None else resolve_build_sha()
        )
        if verify_slots is not None and not (
            jailed_verify and exclusive_verify and self.pool.jailer is not None
        ):
            raise ValueError("verify slots require exclusive jailed verify")
        self.cores = _witness_cores(verify_slots) if verify_slots is not None else []
        self.pins = Pool(tuple(core[0] for core in self.cores[1:]))
        _validate_inventory(hardware, tags, gpu_pool, gpu_min_vram_mib)
        self.hardware = hardware
        self.tags = sorted(set(tags))
        self.gpu_pool = gpu_pool
        self.gpu_min_vram_mib = gpu_min_vram_mib
        self.max_sessions = max_sessions
        self.idle_seconds = idle_seconds
        self.min_host_free_mem_mib = min_host_free_mem_mib
        self.min_ramdisk_free_mib = min_ramdisk_free_mib
        self.mem_overhead_mib = mem_overhead_mib
        self.max_mem_budget_mib = max_mem_budget_mib
        self.max_staging_mib = max_staging_mib
        self.max_staging_files = max_staging_files
        self.enforce_staging_mount = enforce_staging_mount
        self._base_lock = threading.Lock()
        self._bases: dict[_BaseKey, _Flight] = {}
        self._orphans: set[int] = set()
        self._thin_status: dict[str, object] = {}
        self.thin_config = thin_config
        self.thin: tuple[DmThinPool, int] | None = None
        self.sweep_on_start = sweep_on_start
        self.runner_supports_work_mib = runner_supports_work_mib
        self.jailed_verify = jailed_verify
        self.enable_pmu = bool(enable_pmu)
        self.capacity = threading.BoundedSemaphore(max_sessions)
        self.lock = threading.Lock()
        self.sessions: dict[str, _Slot] = {}
        self.exclusive_verify = exclusive_verify
        self._admitted_sessions = 0  # Includes boot and teardown outside the session map.
        self.active_verifies = 0
        self._reserved_mem_mib = 0
        self._reserved_ramdisk_mib = 0
        self._gc_lock = threading.Lock()
        self.stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._start_state: Literal["init", "starting", "running", "failed"] = "init"
        self._start_settled = threading.Event()
        self._start_settled.set()
        self._close_started = threading.Lock()
        self._drain_thread: threading.Thread | None = None
        self._drain_errors: list[Exception] = []
        self._thaws: dict[str, tuple[int, int]] = {}
        self._captures: dict[str, int] = {}
        self._guest_checkpoint_ready = hibernation_runtime is None
        self.hibernation: HibernationController[FirecrackerInteractiveSession] | None = None
        self._nvme_root: Path | None = None
        self._checkpoint_root: Path | None = None
        self._runtime = hibernation_runtime
        if hibernation_runtime is not None:
            if (
                hibernation_config is not None
                or not sweep_on_start
                or thin_config
                or gpu_pool
                or hardware != "cpu_firecracker"
            ):
                raise ValueError(
                    "checkpoint runtime requires a dedicated CPU worker with orphan fencing, no thin disk or separate config"
                )
            _validate_logical_limit(hibernation_runtime, max_sessions)
            self._checkpoint_root = hibernation_runtime.checkpoint_root
        elif hibernation_config is not None:
            self._configure_hibernation(hibernation_config, hibernation_deps or HibernationDeps())
        self.handshakes: set[ssl.SSLSocket] = set()
        self.ticket_enforcer = ticket_enforcer
        # Sleeping sessions send hints and queue wakes too, so they need connections.
        clients = max(
            max_sessions, verify_slots or 1, self.hibernation.max_logical if self.hibernation else 0
        )
        if hibernation_runtime is not None:
            clients = max(clients, max_sessions + hibernation_runtime.sleep_slots)
        self.server = _Server((host, port), self._handler(), 2 * clients + 8)
        if ticket_enforcer and ticket_enforcer.tls:
            self.server.socket = ticket_enforcer.tls.wrap_socket(
                self.server.socket, server_side=True, do_handshake_on_connect=False
            )
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.1}
        )
        self._ticket_poll: Future[None] | None = None
        self.reaper = threading.Thread(target=self._reap)
        self.thin_interval = 5.0
        self._thin_base_sectors: int | None = None
        self.thin_shutdown_s = 2.0
        self.maintenance = threading.Thread(
            target=self._maintain_thin, name="thin-maintenance", daemon=True
        )

    def _configure_hibernation(
        self, hibernation_config: HibernationConfig, deps: HibernationDeps
    ) -> None:
        self._nvme_root = deps.nvme_root
        self._guest_checkpoint_ready = deps.guest_checkpoint_ready is True
        self.hibernation = HibernationController(
            replace(hibernation_config, idle_ttl_ms=max(1, int(self.idle_seconds * 1000))),
            active_capacity=self.max_sessions,
            adapter=deps.adapter or ResidentOnlyAdapter(),
            host=_SessionHost(self),
            sampler=deps.sampler
            or make_host_sampler(self.pool.ramdisk, reserved_disk_bytes=self.reserved_disk_bytes),
            engine=deps.engine,
            now_ms=deps.now_ms,
            sink=deps.sink,
            foreign_slots=lambda: self.active_verifies,
            recover_private_store=self._runtime is not None,
        )

    def _open_checkpoints(self, runtime: HibernationRuntimeConfig) -> None:
        parent = self.pool.cgroup_root / self.pool.parent_cgroup
        if (
            self.pool.quarantined_uids
            or _read_cgroup_populated(parent) is not False
            or (self.pool.records.exists() and any(self.pool.records.iterdir()))
        ):
            raise RuntimeError("unresolved predecessor jail")
        config, deps = build_hibernation_runtime(
            runtime,
            pool=self.pool,
            max_sessions=self.max_sessions,
            max_mem_mib=self.max_mem_mib,
            idle_seconds=self.idle_seconds,
            controller_ref=lambda: self.hibernation,
            reserved_disk_bytes=self.reserved_disk_bytes,
        )
        self._configure_hibernation(config, deps)

    @property
    def port(self) -> int:
        return self.server.server_port

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._start_state != "init" or self.stop_event.is_set() or self.thread.ident:
                raise RuntimeError("worker daemon already started or closed")
            self._start_state = "starting"
            self._start_settled.clear()
        try:
            with contextlib.ExitStack() as rollback:
                self.pool.acquire_namespace_lock()
                rollback.callback(self.pool.release_namespace_lock)

                def close_controller() -> None:
                    if self.hibernation is not None:
                        self.hibernation.close()

                rollback.callback(close_controller)

                def _close_thin() -> None:
                    if self.thin is not None:
                        thin_pool = self.thin[0]
                        self.thin = None
                        thin_pool.close()

                def _stop_server() -> None:
                    if self.thread.is_alive():
                        self.server.shutdown()
                        self.thread.join()
                    self.server.server_close()

                def _stop_reaper() -> None:
                    if self.reaper.is_alive():
                        self.reaper.join()

                def _stop_maintenance() -> None:
                    if self.maintenance.is_alive():
                        self.maintenance.join()

                try:
                    if self.sweep_on_start:
                        self.pool.sweep_orphans()
                        if self.pins.pins:
                            self.pins = Pool(
                                self.pins.pins, quarantine=self.pool.orphan_pins(self.pins.pins)
                            )
                    if self._runtime is not None:
                        self._open_checkpoints(self._runtime)
                    if self.thin_config is not None:
                        config, base = self.thin_config
                        if (
                            not self.sweep_on_start
                            or self.pool.jailer is None
                            or self.pool.has_custom_launcher
                        ):
                            raise RuntimeError(
                                "thin mode requires orphan fencing, built-in jailer and thin device policy"
                            )
                        FirecrackerInteractiveSession.validate_thin_policy()
                        runs = self.pool.ramdisk / "run"
                        runs.mkdir(mode=0o755, exist_ok=True)
                        if os.statvfs(runs).f_flag & os.ST_NODEV:
                            raise RuntimeError("thin jail mounted nodev")
                        pool = DmThinPool(config, initialize=False)
                        self.thin = (pool, base)
                        rollback.callback(_close_thin)
                        device = pool.state.get(base)
                        sectors = pool.sizes[base]
                        if (
                            device.parent
                            or device.phase != "ready"
                            or base not in pool.confirmed
                            or sectors % 2048
                            or not 32 <= sectors // 2048 <= 4096
                        ):
                            raise ValueError("invalid thin work base")
                        self._thin_base_sectors = sectors
                        # Dedicated journal: only the configured template survives restart.
                        self._orphans = {
                            d.id
                            for d in pool.state.devices
                            if not d.parent and d.phase == "ready" and d.id != base
                        }
                        self._refresh_thin_health()
                    if self.cores:
                        # HTTP and reaper threads inherit the housekeeping core.
                        os.sched_setaffinity(0, self.cores[0])
                    if self.hibernation is not None:
                        if self.hibernation.engine is not None and not self.sweep_on_start:
                            raise RuntimeError("checkpoint hibernation requires sweep_on_start")
                        self.hibernation.start()
                        if (
                            self._runtime is not None
                            and self._runtime.checkpoint_required
                            and self.hibernation.state.pressure.hard_freeze_active
                        ):
                            raise RuntimeError("hibernation pressure sampler unavailable")
                    rollback.callback(_stop_server)
                    self.thread.start()
                    self.reaper.start()
                    rollback.callback(_stop_reaper)
                    if self.thin:
                        self.maintenance.start()
                        rollback.callback(_stop_maintenance)
                        self.thin[0].set_maintenance_thread(self.maintenance.ident)
                except BaseException:
                    with self._lifecycle_lock:
                        self._start_state = "failed"
                    self.stop_event.set()
                    raise
                rollback.pop_all()
                with self._lifecycle_lock:
                    self._start_state = "running"
        finally:
            self._start_settled.set()

    def close(self) -> None:
        """Start cleanup and wait at most thin_shutdown_s. Repeat calls return immediately.

        Raise completed cleanup errors; process owners must also call wait_closed().
        """
        deadline = time.monotonic() + self.thin_shutdown_s
        with self._lifecycle_lock:
            if not self._close_started.acquire(blocking=False):
                return
            self.stop_event.set()
        if self.hibernation is not None:
            self.hibernation.stop_admission()

        # Even HTTP shutdown and VM close can block. Transfer ownership to one
        # finisher and bound only the caller's wait, never the owners' lifetime.
        def finish() -> None:
            try:
                with contextlib.ExitStack() as cleanup:
                    cleanup.callback(self._finish_close, deadline)
                    with self.lock:
                        for sock in self.handshakes:
                            with contextlib.suppress(OSError):
                                sock.shutdown(socket.SHUT_RDWR)
                        for sid in reversed(self.sessions) if self.hibernation is None else ():
                            cleanup.callback(self._delete, sid, idle_only=True)
            except Exception as exc:
                logging.getLogger(__name__).exception("worker shutdown failed")
                self._drain_errors.append(exc)

        drain = threading.Thread(target=finish, name="worker-drain", daemon=True)
        drain.start()
        self._drain_thread = drain
        self.wait_closed(max(0, deadline - time.monotonic()))

    def wait_closed(self, timeout: float | None = None) -> bool:
        """After close(), join cleanup. Return False on timeout, True if done or not started.

        The first waiter observing completion (including close) raises any cleanup error.
        """
        drain = self._drain_thread
        if drain is not None:
            drain.join(timeout)
            if drain.is_alive():
                return False
            with self.lock:
                if self._drain_errors:
                    raise self._drain_errors.pop()
        return True

    def _finish_close(self, deadline: float) -> None:
        self._start_settled.wait()
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join()
        self.server.server_close()
        if self.reaper.is_alive():
            self.reaper.join()
        if self._ticket_poll is not None and not self._ticket_poll.done():
            wait([self._ticket_poll])
        # LIFO: remaining sessions, storage, tickets, namespace and UID lease.
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(self._close_pool)
            if self.ticket_enforcer:
                cleanup.callback(self.ticket_enforcer.close)
            if self.thin is not None:
                cleanup.callback(setattr, self, "thin", None)
                cleanup.callback(self._drain_thin, self.thin[0], deadline)
            if self.hibernation is not None:
                if self._start_state != "failed":
                    cleanup.callback(self.hibernation.close)
            else:
                for sid in reversed(list(self.sessions)):
                    cleanup.callback(self._delete, sid)

    def _close_pool(self) -> None:
        try:
            self.pool.close()
        except BaseException:
            self.pool.release_namespace_lock()
            raise

    def _acquire(self, *, verify: bool, vcpus: int = 1) -> int | None:
        # Publish admission before dropping the lock, including the VM boot window.
        with self.lock:
            if self.exclusive_verify:
                if verify and (
                    self.active_verifies >= max(1, len(self.cores) - 1)
                    or self.sessions
                    or self._admitted_sessions
                ):
                    raise _HTTPError(429, "exclusive verify busy")
                if not verify and self.active_verifies:
                    raise _HTTPError(429, "exclusive verify active")
            if verify and self.cores:
                if not self.pins.free:
                    raise _HTTPError(429, "no available verify pins")
                cpu = min(self.pins.free)
                self.pins = self.pins.reserve(cpu, vcpus)
                self.active_verifies += 1
                return cpu
            if not self.capacity.acquire(blocking=False):
                raise _HTTPError(429, "worker at capacity")
            if verify:
                self.active_verifies += 1
            else:
                self._admitted_sessions += 1
            return None

    def _release_session(self) -> None:
        with self.lock:
            self._admitted_sessions -= 1
            self.capacity.release()

    def _thaw_private_mib(self, vm: FirecrackerInteractiveSession) -> int:
        """Ramdisk for the memory image plus the 8 MiB vmstate ceiling of one thawed jail."""
        adapter = self.hibernation.adapter if self.hibernation else None
        real = self._runtime is not None or isinstance(adapter, FirecrackerHibernationAdapter)
        return vm.mem_mib + 8 if real else 0

    def reserve_thaw(self, sid: str, template: FirecrackerInteractiveSession) -> None:
        private = self._thaw_private_mib(template)
        req_disk = template.work_mib + private
        # Until the jail has its own files, the restored image is also held in worker memory.
        image_mem = req_disk if private else 0
        try:
            self._acquire(verify=False)
            try:
                held = self._reserve_resources(
                    template.mem_mib + image_mem,
                    req_disk,
                    include_snapshot_cache=False,
                    check_admission_watermark=False,
                )
            except BaseException:
                self._release_session()
                raise
        except _HTTPError as exc:
            raise HibernationRejected(exc.code, str(exc)) from exc
        with self.lock:
            self._thaws[sid] = held

    def attach_thaw(self, sid: str, vm: FirecrackerInteractiveSession) -> None:
        with self.lock:
            req_mem, req_disk = self._thaws.pop(sid)
            self._reserved_mem_mib -= req_mem
            self._reserved_ramdisk_mib -= req_disk
            self.sessions[sid] = _Slot(
                vm,
                mem_mib=vm.mem_mib,
                work_mib=vm.work_mib,
                private_mib=self._thaw_private_mib(vm),
            )

    def cancel_thaw(self, sid: str) -> None:
        with self.lock:
            req_mem, req_disk = self._thaws.pop(sid)
        self._release_resources(req_mem, req_disk)
        self._release_session()

    def release_resident(self, sid: str) -> None:
        with self.lock:
            slot = self.sessions.pop(sid)
        # A late sweep can confirm the cgroup is gone, but not that the GPU was left clean.
        fault = None if slot.vm.teardown_clean else "VM teardown failed"
        try:
            self._release_gpu(slot.gpu, fault)
        finally:
            self._release_session()

    def reserved_disk_bytes(self) -> int:
        """Disk promised to boots, thaws and captures that may not be written yet."""
        with self.lock:
            return self._reserved_ramdisk_mib << 20

    @contextlib.contextmanager
    def _locked_accounting(self) -> Generator[int]:
        """Hold daemon.lock and yield checkpoint store bytes that are current under it.

        The store read can block on its ledger lock, so it happens before daemon.lock.
        """
        controller = self.hibernation
        if controller is None:
            with self.lock:
                yield 0
            return
        for _ in range(_ACCOUNTING_ATTEMPTS):
            accounting = controller.checkpoint_accounting()
            with self.lock:
                if controller.accounting_is_current(accounting):
                    yield accounting.bytes_used
                    return
        raise _HTTPError(429, "checkpoint store accounting is busy")

    def _projected_mount_used_pct_locked(self, incoming_mib: int = 0) -> float | None:
        """Project mount usage from all reservations plus ``incoming_mib`` not yet reserved.

        ``_reserved_ramdisk_mib`` already includes captures, so they are not added again.
        A thawed jail's private files are fully written before its reservation becomes a
        slot, so measured usage already includes them.
        """
        mount = self._checkpoint_root
        if mount is None:
            return None
        total_bytes, avail_bytes = _statvfs_bytes(mount)
        committed_mib = self._reserved_ramdisk_mib + max(0, incoming_mib)
        return projected_used_pct(total_bytes, avail_bytes, committed_mib << 20)

    def capture_hard_frozen(self) -> bool:
        with self.lock:
            try:
                projected = self._projected_mount_used_pct_locked()
            except OSError:
                return True
            if projected is None or self.hibernation is None:
                return False
            return projected >= self.hibernation.config.pressure.ramdisk_hard_freeze_used_pct

    def reserve_capture(self, sid: str, capture_bytes: int) -> None:
        if type(capture_bytes) is not int or capture_bytes < 0:
            raise ValueError("capture_bytes must be a non-negative integer")
        req_disk = _ceil_mib(capture_bytes)
        try:
            with self._locked_accounting() as used:
                if sid in self._captures:
                    raise _HTTPError(409, "capture already reserved")
                if self.hibernation is not None:
                    projected = self._projected_mount_used_pct_locked(incoming_mib=req_disk)
                    if (
                        projected is not None
                        and projected > self.hibernation.config.pressure.ramdisk_sleep_max_used_pct
                    ):
                        raise _HTTPError(429, "ramdisk sleep watermark exceeded")
                engine = self.hibernation.engine if self.hibernation else None
                if self._runtime and isinstance(engine, LocalCheckpointEngine):
                    limits = engine.store.limits
                    projected_store = used + sum(self._captures.values()) + capture_bytes
                    if projected_store > min(
                        limits.tenant, _store_usable_capacity(limits.capacity, limits.scratch)
                    ):
                        raise _HTTPError(429, "checkpoint store commitment limit exceeded")
                # Seal and read-back verification can each hold a full image in memory.
                self._charge_locked(2 * req_disk, req_disk, _ceil_mib(used))
                self._captures[sid] = capture_bytes
        except _HTTPError as exc:
            raise HibernationRejected(exc.code, str(exc)) from exc

    def release_capture(self, sid: str) -> None:
        with self.lock:
            capture_bytes = self._captures.pop(sid, None)
            if capture_bytes is not None:
                req_disk = _ceil_mib(capture_bytes)
                assert self._reserved_ramdisk_mib >= req_disk >= 0
                self._reserved_ramdisk_mib -= req_disk
                self._reserved_mem_mib -= 2 * req_disk

    def _needs_staging_tmpfs(self, *, has_repo: bool) -> bool:
        return has_repo and (
            self.enforce_staging_mount is True
            or (self.enforce_staging_mount is None and os.geteuid() == 0)
        )

    def _reserve_resources(
        self,
        mem_mib: int,
        work_mib: int,
        *,
        include_snapshot_cache: bool,
        has_repo: bool = False,
        artifact_stage_mib: int = 0,
        check_admission_watermark: bool = True,
    ) -> tuple[int, int]:
        snapshot_disk = (mem_mib + work_mib) if include_snapshot_cache else 0
        staging_disk = (2 * self.max_staging_mib) if has_repo else 0
        req_disk = work_mib + snapshot_disk + staging_disk + max(0, artifact_stage_mib)
        with self._locked_accounting() as used:
            if check_admission_watermark and self.hibernation is not None:
                projected = self._projected_mount_used_pct_locked(incoming_mib=req_disk)
                if (
                    projected is not None
                    and projected
                    >= self.hibernation.config.pressure.ramdisk_admission_stop_used_pct
                ):
                    raise _HTTPError(429, "ramdisk admission watermark exceeded")
            req_mem = mem_mib + self.mem_overhead_mib
            if self._needs_staging_tmpfs(has_repo=has_repo) and not _is_memory_backed_fs(
                self.pool.ramdisk
            ):
                req_mem += staging_disk
            self._charge_locked(req_mem, req_disk, _ceil_mib(used))
        return req_mem, req_disk

    def _charge_locked(self, req_mem: int, req_disk: int, checkpoint_usage: int) -> None:
        """Caller holds daemon.lock across measurement, headroom checks and publication."""
        mem_total, mem_avail = _read_meminfo_mib()
        cg_limit, cg_headroom = _read_cgroup_mem_mib(
            cgroup_root=self.pool.cgroup_root,
            parent_cgroup=self.pool.parent_cgroup,
        )
        ramdisk_total, ramdisk_free = _statvfs_mib(self.pool.ramdisk)
        is_tmpfs = _is_memory_backed_fs(self.pool.ramdisk)
        mem_ceiling = mem_total
        if mem_ceiling > 0:
            effective_mem_avail = mem_avail
            if cg_limit is not None:
                mem_ceiling = min(mem_ceiling, cg_limit)
            if cg_headroom is not None:
                effective_mem_avail = min(effective_mem_avail, cg_headroom)

            active_mem = sum(s.mem_mib + self.mem_overhead_mib for s in self.sessions.values())
            active_mem_growth = sum(
                max(0, (s.mem_mib + self.mem_overhead_mib) - s.vm.resident_mem_mib())
                for s in self.sessions.values()
            )
            active_disk = sum(s.disk_mib for s in self.sessions.values())
            # Private thaw files are fully written, so only work disks can still grow.
            active_work_growth = sum(
                max(0, s.work_mib - s.vm.work_disk_allocated_mib()) for s in self.sessions.values()
            )
            snap_usage = self.pool.snapshot_disk_usage_mib()
            extra_art_mem = 0
            if (
                self.backend.artifact_cache is not None
                and self.backend.artifact_cache is not self.pool.artifact_cache
                and _is_memory_backed_fs(self.backend.artifact_cache.artifacts_dir)
            ):
                extra_art_mem = self.backend.artifact_cache.disk_usage_mib()

            tmpfs_total_mem = (
                (
                    active_disk
                    + snap_usage
                    + checkpoint_usage
                    + self._reserved_ramdisk_mib
                    + req_disk
                )
                if is_tmpfs
                else 0
            ) + extra_art_mem
            tmpfs_growth_mem = (
                (active_work_growth + self._reserved_ramdisk_mib + req_disk) if is_tmpfs else 0
            )

            total_mem_committed = active_mem + self._reserved_mem_mib + req_mem + tmpfs_total_mem
            growth_mem_needed = (
                active_mem_growth + self._reserved_mem_mib + req_mem + tmpfs_growth_mem
            )

            if (
                self.max_mem_budget_mib is not None
                and total_mem_committed > self.max_mem_budget_mib
            ):
                raise _HTTPError(429, "worker memory budget exceeded")
            if growth_mem_needed + self.min_host_free_mem_mib > effective_mem_avail:
                raise _HTTPError(429, "insufficient host memory")
            if total_mem_committed + self.min_host_free_mem_mib > mem_ceiling:
                raise _HTTPError(429, "host memory commitment limit exceeded")
            if (
                active_work_growth
                + self._reserved_ramdisk_mib
                + req_disk
                + self.min_ramdisk_free_mib
                > ramdisk_free
            ):
                raise _HTTPError(429, "insufficient ramdisk space")
            if (
                active_disk
                + snap_usage
                + checkpoint_usage
                + self._reserved_ramdisk_mib
                + req_disk
                + self.min_ramdisk_free_mib
                > ramdisk_total
            ):
                raise _HTTPError(429, "ramdisk commitment limit exceeded")
            self._reserved_mem_mib += req_mem
            self._reserved_ramdisk_mib += req_disk
        else:
            raise _HTTPError(429, "host memory unavailable")

    def _release_resources(self, req_mem: int, req_disk: int) -> None:
        with self.lock:
            assert self._reserved_mem_mib >= req_mem >= 0
            self._reserved_mem_mib -= req_mem
            assert self._reserved_ramdisk_mib >= req_disk >= 0
            self._reserved_ramdisk_mib -= req_disk

    def _open_verified_mirror_fd(self, raw_path: str) -> tuple[int, Path, tuple[int, int]]:
        """Validate repo_root ancestors, repo_root, and descendants; return pinned open dir_fd."""
        if "\x00" in raw_path:
            raise ValueError("mirror not permitted")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            raise ValueError("mirror not permitted")
        try:
            rel = candidate.relative_to(self.repo_root)
        except ValueError as exc:
            raise ValueError("mirror not permitted") from exc
        if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
            raise ValueError("mirror not permitted")

        allowed_uids = _trusted_uids()
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        root_parts = self.repo_root.parts
        if not root_parts or root_parts[0] != "/":
            raise ValueError("mirror root must be absolute")

        try:
            cur_fd = os.open("/", flags)
        except OSError as exc:
            raise ValueError("mirror not permitted") from exc

        try:
            # Walk ancestors of repo_root down to repo_root itself with O_NOFOLLOW.
            for idx, part in enumerate(root_parts[1:]):
                is_repo_root = idx == len(root_parts) - 2
                try:
                    next_fd = os.open(part, flags, dir_fd=cur_fd)
                except OSError as exc:
                    raise ValueError("mirror not permitted") from exc
                os.close(cur_fd)
                cur_fd = next_fd
                st = os.fstat(cur_fd)
                if not stat.S_ISDIR(st.st_mode):
                    raise ValueError("mirror not permitted")
                if st.st_uid not in allowed_uids:
                    raise ValueError("mirror root owner not permitted")
                if is_repo_root:
                    if (st.st_mode & 0o022) != 0:
                        raise ValueError("mirror root permissions too permissive")
                else:
                    if (st.st_mode & 0o022) != 0 and (st.st_mode & stat.S_ISVTX) == 0:
                        raise ValueError("mirror parent permissions too permissive")

            # Walk descendant path components strictly under repo_root.
            for part in rel.parts:
                try:
                    next_fd = os.open(part, flags, dir_fd=cur_fd)
                except OSError as exc:
                    raise ValueError("mirror not permitted") from exc
                os.close(cur_fd)
                cur_fd = next_fd
                st = os.fstat(cur_fd)
                if not stat.S_ISDIR(st.st_mode):
                    raise ValueError("mirror not permitted")
                if (st.st_mode & 0o022) != 0:
                    raise ValueError("mirror permissions too permissive")
                if st.st_uid not in allowed_uids:
                    raise ValueError("mirror owner not permitted")

            final_st = os.fstat(cur_fd)
            mirror = self.repo_root.joinpath(*rel.parts)
            return cur_fd, mirror, (final_st.st_dev, final_st.st_ino)
        except BaseException:
            os.close(cur_fd)
            raise

    def _check_fetch_head_tree_budget(
        self,
        dest: Path,
        *,
        trusted_mirror: list[str],
        env: dict[str, str],
        remaining_bytes: int,
    ) -> None:
        """Sum FETCH_HEAD tree blob sizes and entry count before checkout writes any files."""
        argv = [
            "git",
            *trusted_mirror,
            "-c",
            "core.hooksPath=/dev/null",
            "-C",
            str(dest),
            "ls-tree",
            "-r",
            "-l",
            "-z",
            "FETCH_HEAD",
        ]
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        total_blobs = 0
        entry_count = 0
        buf = bytearray()
        try:
            assert proc.stdout is not None
            with proc.stdout:
                while True:
                    chunk = proc.stdout.read(_COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while True:
                        nul = buf.find(0)
                        if nul < 0:
                            if len(buf) > 1 << 20:
                                raise MirrorError("repository tree listing entry too large")
                            break
                        rec = bytes(buf[:nul])
                        del buf[: nul + 1]
                        if not rec:
                            continue
                        entry_count += 1
                        if entry_count > self.max_staging_files:
                            raise MirrorError("checkout exceeds staging file count budget")
                        meta, sep, _path = rec.partition(b"\t")
                        if not sep:
                            raise MirrorError("malformed git ls-tree record")
                        parts = meta.decode("ascii", errors="strict").split()
                        if len(parts) != 4:
                            raise MirrorError("malformed git ls-tree metadata")
                        obj_type = parts[1]
                        size_str = parts[3]
                        if obj_type == "blob":
                            if not size_str.isdigit():
                                raise MirrorError("malformed git blob size")
                            total_blobs += int(size_str)
                            if total_blobs > remaining_bytes:
                                raise MirrorError("checkout exceeds staging disk budget")
            if buf:
                raise MirrorError("truncated git ls-tree output")
            rc = proc.wait(timeout=30)
            if rc != 0:
                raise MirrorError("mirror git ls-tree failed")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    proc.wait(timeout=5)
            raise

    def _checkout(self, req: _Repo, dest: Path) -> tuple[str | None, str | None]:
        max_bytes = self.max_staging_mib * 1024 * 1024
        trusted_mirror: list[str] = []
        staged_mirror: Path | None = None
        checkout_identity: str | None = None
        if req.repo_path is not None:
            mirror_fd, mirror, _mirror_id = self._open_verified_mirror_fd(req.repo_path)
            staged_mirror = dest.parent / f".mirror-{uuid.uuid4().hex[:8]}"
            staged_mirror.mkdir(mode=0o700)
            try:
                _copy_git_dir_from_fd(
                    mirror_fd,
                    staged_mirror,
                    allowed_uids=_trusted_uids(),
                    max_bytes=max_bytes,
                    max_files=self.max_staging_files,
                )
            except BaseException:
                shutil.rmtree(staged_mirror, ignore_errors=True)
                raise
            finally:
                os.close(mirror_fd)
            trusted_mirror = ["-c", f"safe.directory={staged_mirror}"]
            fetch_source = staged_mirror.as_uri()
            checkout_identity = mirror.as_uri()
            proto = "file"
        elif req.repo_url is not None:
            if req.repo_url not in self.urls:
                raise ValueError("remote not permitted")
            fetch_source, checkout_identity, proto = req.repo_url, req.repo_url, "https"
        else:
            dest.mkdir()
            return None, None
        # Never run hooks, credentials, external transports, or configured filters.
        env = {
            "PATH": os.defpath,
            "HOME": "/nonexistent",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ALLOW_PROTOCOL": proto,
            "GIT_TERMINAL_PROMPT": "0",
        }

        def make_fsize_limiter(limit_bytes: int) -> Callable[[], None]:
            capped = max(1, limit_bytes)

            def _apply() -> None:
                resource.setrlimit(resource.RLIMIT_FSIZE, (capped, capped))

            return _apply

        def git(*args: str, fsize_limit: int | None = None) -> str:
            preexec = make_fsize_limiter(fsize_limit) if fsize_limit is not None else None
            try:
                result = subprocess.run(
                    [
                        "git",
                        *trusted_mirror,
                        "-c",
                        "core.hooksPath=/dev/null",
                        "-c",
                        "http.followRedirects=false",
                        "-c",
                        "fetch.unpackLimit=1",
                        "-c",
                        "transfer.unpackLimit=1",
                        "-c",
                        "gc.auto=0",
                        "-C",
                        str(dest),
                        *args,
                    ],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                    check=True,
                    preexec_fn=preexec,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise MirrorError("mirror git operation failed") from exc
            return result.stdout.decode().strip()

        try:
            dest.mkdir()
            git("init", "-q", "--template=")
            git(
                "fetch",
                "--depth=1",
                "--no-tags",
                "--no-recurse-submodules",
                "--",
                fetch_source,
                req.base_sha or "HEAD",
                fsize_limit=max_bytes,
            )
            sha = git("rev-parse", "FETCH_HEAD^{commit}")
            if req.base_sha and sha != req.base_sha:
                raise MirrorError("mirror returned the wrong commit")
            fetched_bytes = _dir_size_bytes(dest)
            if fetched_bytes > max_bytes:
                raise MirrorError("fetched repository exceeds staging disk budget")
            remaining_bytes = max_bytes - fetched_bytes
            self._check_fetch_head_tree_budget(
                dest,
                trusted_mirror=trusted_mirror,
                env=env,
                remaining_bytes=remaining_bytes,
            )
            git("checkout", "-q", "--detach", sha, fsize_limit=max(1, remaining_bytes))
            # FETCH_HEAD embeds host paths. The guest needs only the detached commit.
            (dest / ".git" / "FETCH_HEAD").unlink()
            if _dir_size_bytes(dest) > max_bytes:
                raise MirrorError("checkout exceeds staging disk budget")
            return sha, checkout_identity
        finally:
            if staged_mirror is not None:
                # Preserve checkout failures. On success _workspace also verifies
                # the staging tree before moving the repo into the pack root.
                shutil.rmtree(staged_mirror, ignore_errors=True)

    @contextlib.contextmanager
    def _workspace(self, req: _Repo) -> Generator[tuple[Path, str | None, str | None]]:
        tmp_path = self.pool.claim_staging("checkout-")
        mounted = False
        try:
            want_mount = self._needs_staging_tmpfs(has_repo=bool(req.repo_path or req.repo_url))
            if want_mount:
                budget_mib = (
                    (2 * self.max_staging_mib)
                    if req.repo_path is not None
                    else self.max_staging_mib
                )
                mount_bin = shutil.which("mount") or "/usr/bin/mount"
                try:
                    res = subprocess.run(
                        [
                            mount_bin,
                            "-t",
                            "tmpfs",
                            "-o",
                            f"size={budget_mib}m,nr_inodes={self.max_staging_files + 1024},mode=0700,nodev,nosuid,noexec",
                            "tmpfs",
                            str(tmp_path),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        check=False,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise MirrorError("failed to mount bounded staging filesystem") from exc
                if res.returncode != 0:
                    raise MirrorError("failed to mount bounded staging filesystem")
                mounted = True
            dest = tmp_path / "repo"
            sha, source = self._checkout(req, dest)
            if list(tmp_path.iterdir()) != [dest]:
                raise MirrorError("unexpected files after staging cleanup")
            root = tmp_path / "root"
            root.mkdir()
            yield dest.rename(root / "repo"), sha, source
        finally:
            try:
                self._cleanup_staging(tmp_path, mounted)
            finally:
                self.pool.release_staging(tmp_path)

    @staticmethod
    def _cleanup_staging(path: Path, mounted: bool) -> None:
        try:
            if mounted or path.is_mount():
                umount = shutil.which("umount") or "/usr/bin/umount"
                for flags in ([], ["-l"]):
                    try:
                        result = subprocess.run(
                            [umount, *flags, str(path)],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=10,
                            check=False,
                        )
                    except (OSError, subprocess.SubprocessError):
                        continue
                    if not result.returncode and not path.is_mount():
                        break
            if path.is_mount():
                logging.warning("staging cleanup deferred to startup: %s", path)
            else:
                shutil.rmtree(path)
        except OSError:
            logging.exception("staging cleanup deferred to startup: %s", path)

    def _restore_source(self, req: _Create) -> tuple[str, str] | None:
        if not req.use_snapshot or not req.repo_path or not self.pool.cached():
            return None
        resolved = self._mirror_source(req)
        if resolved and self.pool.can_restore(*resolved, req.vcpus, req.mem_mib, req.work_mib):
            return resolved
        return None

    def _mirror_source(self, req: _Create) -> tuple[str, str] | None:
        assert req.repo_path
        fd, mirror, _ = self._open_verified_mirror_fd(req.repo_path)
        try:
            # Do not trust Git with a tree containing symlinks, writable
            # descendants, alternates or gitfiles. Keep the root pinned throughout.
            _copy_git_dir_from_fd(
                fd,
                mirror,
                allowed_uids=_trusted_uids(),
                max_bytes=self.max_staging_mib << 20,
                max_files=self.max_staging_files,
                validate_only=True,
            )
            root = Path(f"/proc/self/fd/{fd}")
            git = root / ".git" if (root / ".git").is_dir() else root
            result = subprocess.run(
                [
                    "git",
                    "--no-replace-objects",
                    f"--git-dir={git}",
                    "-c",
                    "core.hooksPath=/dev/null",
                    "rev-parse",
                    "--verify",
                    (req.base_sha or "HEAD") + "^{commit}",
                ],
                env={
                    "PATH": os.defpath,
                    "HOME": "/nonexistent",
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_ALLOW_PROTOCOL": "",
                    "GIT_NO_LAZY_FETCH": "1",
                },
                pass_fds=(fd,),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            sha = result.stdout.strip().decode("ascii")
            if (
                result.returncode
                or len(sha) not in (40, 64)
                or (req.base_sha and req.base_sha != sha)
            ):
                return None
            return mirror.as_uri(), sha
        except subprocess.TimeoutExpired:
            return None
        finally:
            os.close(fd)

    def _thin_source(self, req: _Create) -> tuple[str, str]:
        if req.repo_path:
            resolved = self._mirror_source(req)
            if not resolved:
                raise MirrorError("cannot resolve mirror commit")
            return resolved
        url = req.repo_url
        if not url or url not in self.urls:
            raise ValueError("remote not permitted")
        if req.base_sha:
            return url, req.base_sha
        try:
            result = subprocess.run(
                ["git", "ls-remote", "--exit-code", "--", url, "HEAD"],
                env={
                    "PATH": os.defpath,
                    "HOME": "/nonexistent",
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_ALLOW_PROTOCOL": "https",
                    "GIT_TERMINAL_PROMPT": "0",
                },
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise MirrorError("cannot resolve remote commit") from exc
        match = re.fullmatch(rb"([0-9a-f]{40}|[0-9a-f]{64})\tHEAD\n?", result.stdout)
        if not match:
            raise MirrorError("invalid remote HEAD")
        return url, match[1].decode("ascii")

    def _build_base(self, pool: DmThinPool, req: _Create, key: _BaseKey) -> int:
        source, sha, size = key
        tmp: Path | None = None
        reservation = self._reserve_resources(0, size, include_snapshot_cache=False, has_repo=True)
        try:
            tmp = self.pool.claim_staging("thin-pack-")
            image = tmp / "work.ext4"
            pinned = req.model_copy(update={"base_sha": sha})
            with self._workspace(pinned) as (repo, actual_sha, identity):
                if (actual_sha, identity) != (sha, source):
                    raise MirrorError("checkout identity changed")
                if os.geteuid() == 0:
                    for root, dirs, files in os.walk(repo, followlinks=False):
                        for name in dirs + files:
                            os.chown(Path(root) / name, 1000, 1000, follow_symlinks=False)
                    os.chown(repo, 1000, 1000, follow_symlinks=False)
                subprocess.run(
                    [
                        shutil.which("mke2fs") or "/usr/sbin/mke2fs",
                        "-q",
                        "-t",
                        "ext4",
                        "-b",
                        "4096",
                        "-O",
                        "^has_journal",
                        "-d",
                        str(repo.parent),
                        str(image),
                        f"{size}M",
                    ],
                    check=True,
                    timeout=300,
                )
            self._check_pressure(pool)
            return pool.import_base(image)
        finally:
            try:
                if tmp is not None:
                    shutil.rmtree(tmp)
            except OSError:
                logging.exception("thin pack cleanup deferred to startup")
            finally:
                if tmp is not None:
                    self.pool.release_staging(tmp)
                self._release_resources(*reservation)

    def _check_pressure(self, pool: DmThinPool) -> None:
        while True:
            pool.check_maintenance_progress(0.5)
            # Read-only status probe. Import and snapshot recheck under the pool lock.
            try:
                with maintenance_budget(5):
                    high = pool.high()
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                raise ThinUnavailable("thin pool unavailable") from exc
            if not high:
                return
            if not self._evict_base(pool):
                raise ThinPressure("allocation denied")

    def _evict_base(self, pool: DmThinPool) -> bool:
        tried: set[_BaseKey] = set()
        while True:
            with self._base_lock:
                for key, flight in self._bases.items():
                    if key in tried or flight.pins or flight.retiring or not flight.result.done():
                        continue
                    device = flight.result.result()
                    done = flight.retiring = threading.Event()
                    break
                else:
                    return False
            retiring = False
            try:
                with maintenance_budget(0.5), pool.maintenance_lock():
                    if pool.state.get(device).refs:
                        tried.add(key)
                        continue
                    # Once release starts even an uncertain outcome precludes reuse.
                    retiring = True
                    if not pool.release(device):
                        raise ThinUnavailable("base retirement pending")
                    return True
            except TimeoutError as exc:
                raise ThinUnavailable("base retirement deadline") from exc
            finally:
                with self._base_lock:
                    if retiring:
                        del self._bases[key]
                    flight.retiring = None
                    done.set()

    @contextlib.contextmanager
    def _session_workspace(
        self, req: _Create
    ) -> Generator[tuple[Path | None, str | None, str | None, tuple[DmThinPool, int] | None]]:
        if not self.thin or not (req.repo_path or req.repo_url):
            with self._workspace(req) as (dest, sha, source):
                yield dest, sha, source, self.thin
            return
        pool, _ = self.thin
        source, sha = self._thin_source(req)
        key = (source, sha, req.work_mib)
        full = False
        while True:
            with self._base_lock:
                cached = self._bases.get(key)
                pending = cached.retiring if cached else None
                if not pending and (cached or len(self._bases) < _MAX_REPO_BASES):
                    leader = cached is None
                    flight = self._bases.pop(key) if cached else _Flight()
                    self._bases[key] = flight
                    flight.pins += 1
                    break
                if not pending and full:
                    raise _HTTPError(429, "all thin repo bases busy")
            if pending:
                if not pending.wait(1):
                    raise ThinUnavailable("base retirement pending")
            else:
                full = not self._evict_base(pool)
        pressured = False
        try:
            if leader:
                try:
                    self._check_pressure(pool)
                    flight.result.set_result(self._build_base(pool, req, key))
                except BaseException as exc:
                    with self._base_lock:
                        del self._bases[key]
                    flight.result.set_exception(exc)
                    raise
            device = flight.result.result()
            self._check_pressure(pool)
            yield None, sha, source, (pool, device)
        except ThinPressure:
            pressured = True
            raise
        finally:
            with self._base_lock:
                flight.pins -= 1
            if pressured:
                # The last waiter can now retire even the just-imported base.
                try:
                    self._check_pressure(pool)
                except ThinPressure:
                    pass
                except Exception:
                    # Never mask the admission error; startup sweep remains the backstop.
                    logging.exception("thin base reclamation failed")

    @staticmethod
    def _seed_guest(vm: FirecrackerInteractiveSession, patch: str) -> None:
        if not inspect_unified_diff(patch, ("*",), ()).ok:
            raise ValueError("invalid seed patch")
        # Keep untrusted Git inputs inside the disposable guest, never in the snapshot.
        path = f"/tmp/relay-{uuid.uuid4().hex}"
        data = base64.b64encode(patch.encode()).decode("ascii")
        for offset in range(0, len(data), 32768):
            chunk = data[offset : offset + 32768]
            ClusterWorkerDaemon._jailed_setup(vm, f"printf %s {chunk} >> {path}", 30)
        digest = hashlib.sha256(patch.encode()).hexdigest()
        setup = (
            f'base64 -d {path} > {path}.diff && echo "{digest}  {path}.diff" '
            f"| sha256sum -c - && git update-index --refresh && "
            f"git apply --index --whitespace=nowarn -- {path}.diff && rm -- {path} {path}.diff"
        )
        try:
            ClusterWorkerDaemon._jailed_setup(vm, setup, 60)
        except _HTTPError as exc:
            if exc.code == 500:
                raise _HTTPError(400, "seed apply failed") from exc
            raise

    def _gpu_command(self, lease: GpuLease | None, command: str) -> str:
        # Per-command visibility only. Device passthrough/ACLs belong to the launcher;
        # never mutate the shared daemon environment between concurrent requests.
        if lease is None or self.gpu_pool is None:
            return command
        env = self.gpu_pool.isolation_env(lease)
        return shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), "bash", "-c", command])

    def _reserve_gpu(self, owner: str) -> GpuLease | None:
        if self.gpu_pool is None:
            return None
        try:
            return self.gpu_pool.reserve(min_vram_mib=self.gpu_min_vram_mib, owner=owner)
        except GpuPoolExhausted as exc:
            raise _HTTPError(503, "GPU unavailable") from exc

    def _release_gpu(self, lease: GpuLease | None, fault: str | None) -> None:
        if lease is not None and self.gpu_pool is not None:
            self.gpu_pool.release(lease, dirty=fault is not None, fault_reason=fault)

    def _close_gpu_vm(self, vm: FirecrackerInteractiveSession | None, gpu: GpuLease | None) -> None:
        """Non-passthrough VMs quarantine only on failed or unverified teardown.

        No VM means no exposure. Neither preflight failures nor cleanly reaped
        timeouts dirty a lease, regardless of jailer or security acceptance.
        """
        fault = None
        try:
            if vm is not None:
                fault = "VM teardown failed"
                vm.close()
                if gpu is None or vm.teardown_clean:
                    fault = None
        finally:
            self._release_gpu(gpu, fault)

    def _publish_slot(
        self,
        sid: str,
        req: _Create,
        vm: FirecrackerInteractiveSession,
        gpu: GpuLease | None,
        held: tuple[int, int],
    ) -> None:
        """Move boot-time reservations onto a session slot. Caller holds ``lock``."""
        req_mem, req_disk = held
        assert self._reserved_mem_mib >= req_mem >= 0
        assert self._reserved_ramdisk_mib >= req_disk >= 0
        self._reserved_mem_mib -= req_mem
        self._reserved_ramdisk_mib -= req_disk
        self.sessions[sid] = _Slot(
            vm,
            gpu=gpu,
            mem_mib=req.mem_mib,
            work_mib=req.work_mib if self.thin is None else 0,
        )

    def _check_limits(self, req: _Create | _Verify | _Exec) -> None:
        if isinstance(req, _Repo) and req.mem_mib > self.max_mem_mib:
            raise _HTTPError(400, "mem_mib exceeds worker limit")
        if isinstance(req, (_Verify, _Exec)) and req.timeout_s > self.max_timeout_s:
            raise _HTTPError(400, "timeout_s exceeds worker limit")

    def _session_fits_checkpoint_limits(self, mem_mib: int, work_mib: int) -> bool:
        if self.hibernation is None:
            return True
        if self._runtime is None and not isinstance(
            self.hibernation.adapter, FirecrackerHibernationAdapter
        ):
            return True
        engine = self.hibernation.engine
        if not isinstance(engine, LocalCheckpointEngine):
            return True
        limits = engine.store.limits
        mem_bytes = mem_mib << 20
        work_bytes = work_mib << 20
        capture_bytes = _projected_capture_bytes(mem_mib, work_mib)
        usable = _store_usable_capacity(limits.capacity, limits.scratch)
        return (
            mem_bytes <= limits.memory
            and work_bytes <= limits.disk
            and max(mem_bytes, work_bytes) <= _sandbox_bounds.MAX_FILE_BYTES
            and 2 * capture_bytes <= min(limits.attempt, limits.tenant, usable)
        )

    def _create(self, req: _Create) -> dict[str, object]:
        self._check_limits(req)
        effective_work_mib = req.work_mib if self.thin is None else 0
        fits_checkpoint = self._session_fits_checkpoint_limits(req.mem_mib, effective_work_mib)
        if self._runtime is not None and self._runtime.checkpoint_required:
            if not self._guest_checkpoint_ready:
                raise _HTTPError(503, "guest checkpoint capability unverified")
            if not fits_checkpoint:
                raise _HTTPError(400, "session exceeds checkpoint size limits")
            if not req.use_snapshot or req.bridge_gateway:
                raise _HTTPError(400, "session cannot checkpoint")
        try:
            self._acquire(verify=False)
        except _HTTPError:
            if self.hibernation is not None:
                self.hibernation.note_backlog()
            raise
        sid = uuid.uuid4().hex
        registered = False
        gpu = None
        req_mem = 0
        req_disk = 0
        vm: FirecrackerInteractiveSession | None = None
        try:
            gpu = self._reserve_gpu("session")
            if self.hibernation is not None:
                quiesceable = (
                    self.hibernation.engine is not None
                    and fits_checkpoint
                    and (self._runtime is None or self._guest_checkpoint_ready)
                    and (
                        bool(req.use_snapshot)
                        or not isinstance(self.hibernation.adapter, FirecrackerHibernationAdapter)
                    )
                )
                self.hibernation.register(
                    sid,
                    tenant=self._tenant,
                    capabilities=SessionCapabilities(
                        has_gpu=gpu is not None,
                        quiesceable=quiesceable,
                        has_external_drive=self.thin_config is not None,
                        has_network=req.bridge_gateway,
                    ),
                    resident_bytes=req.mem_mib << 20,
                    capture_bytes=_projected_capture_bytes(req.mem_mib, effective_work_mib),
                )
                registered = True
            if (
                req.seed_patch
                and not inspect_unified_diff(req.seed_patch, self.patch_paths, self.frozen_paths).ok
            ):
                raise _HTTPError(400, "seed patch rejected")
            if self.thin_config and self.thin is None:
                raise _HTTPError(503, "thin pool offline")
            # Join repo flights before contending with dd; import and snapshot check pressure.
            if self.thin is not None and not (req.repo_path or req.repo_url):
                pool, base = self.thin
                try:
                    sectors = getattr(self, "_thin_base_sectors", None)
                    if sectors is None:
                        sectors = pool.sizes.get(base)
                    if sectors != req.work_mib * 2048:
                        raise _HTTPError(400, "work_mib must match thin base")
                    self._check_pressure(pool)
                except ThinPressure as exc:
                    raise _HTTPError(429, "thin pool high watermark") from exc
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    raise ThinUnavailable("thin pool unavailable") from exc
            hit = self._restore_source(req) if self.thin is None else None
            if hit is not None:
                req_mem, req_disk = self._reserve_resources(
                    req.mem_mib, req.work_mib, include_snapshot_cache=False, has_repo=False
                )
                try:
                    vm = self.pool.create(
                        checkout_identity=hit[0],
                        base_sha=hit[1],
                        vcpus=req.vcpus,
                        mem_mib=req.mem_mib,
                        work_mib=req.work_mib,
                        bridge_gateway=req.bridge_gateway,
                        vsock_port=req.vsock_port,
                        restore_only=True,
                    )
                except RestoreMiss:
                    self._release_resources(req_mem, req_disk)
                    req_mem = req_disk = 0
            if vm is None:
                req_mem, req_disk = self._reserve_resources(
                    req.mem_mib,
                    req.work_mib if self.thin is None else 0,
                    include_snapshot_cache=req.use_snapshot and self.thin is None,
                    has_repo=self.thin is None and bool(req.repo_path or req.repo_url),
                    artifact_stage_mib=self.pool.pending_artifact_stage_mib(),
                )
                with self._session_workspace(req) as (dest, sha, source, thin):
                    vm = self.pool.create(
                        dest if source else None,
                        base_sha=sha,
                        checkout_identity=source,
                        vcpus=req.vcpus,
                        mem_mib=req.mem_mib,
                        work_mib=req.work_mib,
                        use_snapshot=req.use_snapshot and self.thin is None,
                        thin=thin,
                        bridge_gateway=req.bridge_gateway,
                        vsock_port=req.vsock_port,
                    )
            if (
                self._runtime is not None
                and self._runtime.checkpoint_required
                and (
                    not self._guest_checkpoint_ready
                    or not vm.snapshot_memory
                    or vm.thin_work
                    or vm.pinned_cpu is not None
                    or vm.has_gateway
                )
            ):
                raise _HTTPError(503, "session cannot checkpoint")
            if req.seed_patch:
                self._seed_guest(vm, req.seed_patch)
            response: dict[str, object] = {
                "session_id": sid,
                "node": self.node,
                "daemon_id": self.daemon_id,
                "boot_ms": vm.boot_ms,
                "guest_cid": vm.guest_cid,
                "restored_from_snapshot": vm.restored_from_snapshot,
            }
            with self.lock:
                if self.stop_event.is_set():
                    raise _HTTPError(503, "worker stopping")
                self._publish_slot(sid, req, vm, gpu, (req_mem, req_disk))
                req_mem = 0
                req_disk = 0
            if self.hibernation is not None:
                response["hibernation"] = self.hibernation.activate(sid, vm)
            return response
        except BaseException as error:
            if self.hibernation is not None and registered and vm is not None:
                # The slot, memory and GPU stay charged until the controller confirms the
                # jail is gone. It then frees them once, through release_resident.
                with self.lock:
                    if sid not in self.sessions:
                        self._publish_slot(sid, req, vm, gpu, (req_mem, req_disk))
                self.hibernation.abort_boot(sid, vm)
            else:
                try:
                    if self.hibernation is not None and registered:
                        self.hibernation.abort_boot(sid, None)
                    self._close_gpu_vm(vm, gpu)
                finally:
                    if req_mem or req_disk:
                        self._release_resources(req_mem, req_disk)
                    self._release_session()
            if isinstance(error, ThinPressure):
                raise _HTTPError(429, "thin pool high watermark") from error
            if isinstance(error, ThinUnavailable):
                raise _HTTPError(503, "thin pool unavailable") from error
            raise

    def _verify(self, req: _Verify) -> dict[str, object]:
        """Run one-shot verification and return daemon-attested metadata plus raw runner receipt.

        Output is daemon-attested execution metadata, not frontier evidence until a trusted
        Witness independently replays and binds the problem specification.
        """
        if "public_receipt" in req.model_fields_set:
            signer = self._public_signer
            if (
                signer is None
                or req.public_receipt is None
                or req.request_nonce is None
                or req.hostile_parent_nonce is not None
                or req.base_sha is None
            ):
                raise _HTTPError(400, "invalid request")
            _check_public_labels(
                self.node,
                signer.alias,
                signer.key_id,
                self.daemon_id,
                labels=(
                    req.public_receipt.attempt_public_id,
                    req.public_receipt.fact_id,
                    req.request_nonce,
                ),
                dvr_manifest_sha256=req.public_receipt.dvr_manifest_sha256,
            )
            _check_public_fields(
                signer.alias, signer.key_id, req.public_receipt, req.request_nonce, req.base_sha
            )
        # Without the stage disk the judge fails on the read-only image, which would look
        # like a verdict on the candidate. Only jailed workers can have a stage disk.
        if not self.stage_mib and is_commit_golf_request(req.problem_id, req.verify_cmd):
            raise _HTTPError(500, "commit.golf needs a worker with --jailed-verify and --stage-mib")
        self._check_limits(req)
        if self.jailed_verify:
            return self._verify_jailed(req)
        if not self.runner_supports_work_mib and req.work_mib != LEGACY_RUNNER_WORK_MIB:
            raise _HTTPError(400, f"legacy runner requires work_mib={LEGACY_RUNNER_WORK_MIB}")
        self._acquire(verify=True)
        gpu = None
        fault = None
        req_mem = 0
        req_disk = 0
        try:
            gpu = self._reserve_gpu("verify")
            req_mem, req_disk = self._reserve_resources(
                req.mem_mib,
                req.work_mib,
                include_snapshot_cache=False,
                has_repo=bool(req.repo_path or req.repo_url),
                artifact_stage_mib=self.backend.pending_artifact_stage_mib(),
            )
            with self._workspace(req) as (dest, sha, _):
                binding = (
                    {}
                    if req.hostile_parent_nonce is not None and req.hostile_set_sha256 is None
                    else _stage_fp2(
                        dest,
                        sha,
                        req.verify_cmd,
                        requested_problem_id=req.problem_id,
                        hostile=req.hostile_parent_nonce is not None,
                    )
                )
                failure: str | None = None
                script = req.verify_cmd
                if req.patch:
                    if (
                        not sha
                        or not inspect_unified_diff(
                            req.patch, self.patch_paths, self.frozen_paths
                        ).ok
                    ):
                        raise _PatchRejected("patch rejected")
                    try:
                        with tempfile.NamedTemporaryFile(
                            dir=dest, mode="w", encoding="utf-8", delete=False
                        ) as patch:
                            patch.write(req.patch)
                        os.chmod(patch.name, 0o644)
                    except OSError as exc:
                        raise _HTTPError(500, "legacy verify setup failed") from exc
                    name = shlex.quote(Path(patch.name).name)
                    # The one-shot runner cannot persist a checkout across invocations.
                    # Keep Git in the guest, suppress setup output and tag only setup
                    # errors, never infer them from a verifier's numeric exit status.
                    failure = f"swarmlab-setup-failed-{uuid.uuid4().hex}"
                    apply = (
                        "git apply --no-index"
                        if binding
                        else "git update-index --refresh && git apply --index"
                    )
                    script = (
                        f"if ! (set -u; {apply} -- {name} && rm -- {name} && test ! -e {name}"
                        f") >/dev/null 2>&1; then echo {failure} >&2; exit 125; fi\n"
                        f"exec bash -c {shlex.quote(req.verify_cmd)}"
                    )
                backend = replace(
                    self.backend,
                    vcpus=req.vcpus,
                    mem_mib=req.mem_mib,
                    work_mib=req.work_mib if self.runner_supports_work_mib else None,
                )
                request = ExecutionRequest(
                    dest, ("bash", "-c", self._gpu_command(gpu, script)), req.timeout_s, {}
                )
                try:
                    fault = "runner failed without clean receipt"
                    receipt, environment_digest = backend.run_verified_receipt(request)
                    if not receipt.firecracker_rc or (
                        receipt.timed_out and receipt.firecracker_rc == 124
                    ):
                        fault = None
                except ValidationError as exc:
                    raise _HTTPError(502, "invalid runner receipt") from exc
                finally:
                    if backend.runner_started is False:
                        fault = None
                if (
                    failure is not None
                    and receipt.exit_code == 125
                    and not receipt.timed_out
                    and receipt.stdout == ""
                    and receipt.stderr == f"{failure}\n"
                ):
                    raise _HTTPError(500, "legacy verify setup failed")
                patch_sha256 = hashlib.sha256(req.patch.encode("utf-8")).hexdigest()
                verify_cmd_sha256 = hashlib.sha256(req.verify_cmd.encode("utf-8")).hexdigest()
                security_acceptance = bool(backend.security_acceptance)
                return {
                    "node": self.node,
                    "daemon_id": self.daemon_id,
                    "environment_digest": environment_digest,
                    "base_sha": sha,
                    **binding,
                    "patch_sha256": patch_sha256,
                    "verify_cmd_sha256": verify_cmd_sha256,
                    "runner_receipt": receipt.model_dump(),
                    "security_acceptance": security_acceptance,
                    **self._sign_verify_reply(
                        req,
                        receipt=receipt,
                        environment_digest=environment_digest,
                        base_sha=sha,
                        mirror_tree_sha256=binding.get("mirror_tree_sha256"),
                        patch_sha256=patch_sha256,
                        verify_cmd_sha256=verify_cmd_sha256,
                        security_acceptance=security_acceptance,
                    ),
                }
        finally:
            self._release_gpu(gpu, fault)
            with self.lock:
                self.active_verifies -= 1
            if req_mem or req_disk:
                self._release_resources(req_mem, req_disk)
            self.capacity.release()

    def _verify_jailed(self, req: _Verify) -> dict[str, object]:
        """Run one-shot verification inside a fresh jailed Firecracker microVM.

        The VM is cold booted (never restored from a snapshot), has no gateway bridge and
        no network interface, and runs the verifier as guest uid 1000 on a read-only
        rootfs. ``security_acceptance`` is True only when the VM really ran under the
        jailer and its teardown was verified clean. The output is still daemon-attested
        execution metadata until a trusted Witness binds the problem specification.
        """
        has_repo = bool(req.repo_path or req.repo_url)
        if req.patch and (
            not has_repo
            or not inspect_unified_diff(req.patch, self.patch_paths, self.frozen_paths).ok
        ):
            raise _PatchRejected("patch rejected")
        if not accepts_shape(bool(self.cores), req.vcpus):
            raise _HTTPError(400, "pinned verify requires one vCPU")
        cpu = self._acquire(verify=True, vcpus=req.vcpus)
        gpu = None
        attempted = False
        timed_out = False
        req_mem = 0
        req_disk = 0
        vm: FirecrackerInteractiveSession | None = None
        try:
            req_mem, req_disk = self._reserve_resources(
                req.mem_mib,
                req.work_mib + self.stage_mib,
                include_snapshot_cache=False,
                has_repo=has_repo,
                artifact_stage_mib=self.pool.pending_artifact_stage_mib(),
            )
            start = time.monotonic()
            result = None
            vm_wall_ms = 0.0
            base_sha: str | None = None
            setup: str | None = None
            try:
                gpu = self._reserve_gpu("verify")
                with self._workspace(req) as (dest, sha, source):
                    base_sha = sha
                    binding = (
                        {}
                        if req.hostile_parent_nonce is not None and req.hostile_set_sha256 is None
                        else _stage_fp2(
                            dest,
                            sha,
                            req.verify_cmd,
                            requested_problem_id=req.problem_id,
                            hostile=req.hostile_parent_nonce is not None,
                        )
                    )
                    if req.patch:
                        if not sha:
                            raise _PatchRejected("patch rejected")
                        with tempfile.NamedTemporaryFile(
                            dir=dest,
                            mode="w",
                            encoding="utf-8",
                            prefix=".swarmlab-patch-",
                            suffix=".diff",
                            delete=False,
                        ) as patch:
                            patch.write(req.patch)
                        # Keep the patch readable across UIDs. Git index writes and patch
                        # removal also require the guest init's checkout ownership handoff;
                        # the checked setup below fails closed if either operation fails.
                        os.chmod(patch.name, 0o644)
                        name = shlex.quote(Path(patch.name).name)
                        # mke2fs -d and guest chown -R invalidate index stat entries.
                        # Refresh clean entries without -q so dirty files abort setup.
                        apply = (
                            "git apply --no-index"
                            if binding
                            else "git update-index --refresh; git apply --index"
                        )
                        setup = f"set -eu; {apply} -- {name}; rm -f -- {name}; test ! -e {name}"
                    attempted = True
                    vm = self.pool.create(
                        dest if source else None,
                        base_sha=sha,
                        checkout_identity=source,
                        vcpus=req.vcpus,
                        mem_mib=req.mem_mib,
                        work_mib=req.work_mib,
                        stage_mib=self.stage_mib,
                        use_snapshot=False,
                        pinned_cpu=cpu,
                        bridge_gateway=False,
                    )
                    if cpu is not None:
                        with self.lock:
                            self.pins = self.pins.activate(cpu)
                root_read_only, nic_count = _vm_isolation(vm)
                verify_timeout_s = req.timeout_s
                # Only commit.golf workers have a stage disk.
                if self.stage_mib:
                    verify_timeout_s = _commit_golf_preflight(vm, verify_timeout_s)
                if setup is not None:
                    verify_timeout_s = self._jailed_setup(vm, setup, verify_timeout_s)
                from swarmlab.sandbox.host_telemetry import (
                    HostTelemetryCollector,
                    detect_telemetry_anomalies,
                )

                command = self._gpu_command(gpu, f"bash -c {shlex.quote(req.verify_cmd)}")
                with HostTelemetryCollector(
                    getattr(vm, "telemetry_target", None), enable_pmu=self.enable_pmu
                ) as collector:
                    exec_start = time.monotonic()
                    try:
                        result = vm.exec(command, cwd="/work/repo", timeout_s=verify_timeout_s)
                    except GuestTimeoutError:
                        timed_out = True
                    finally:
                        vm_wall_ms = (time.monotonic() - exec_start) * 1000
                if result is not None:
                    timed_out = _guest_timed_out(result, verify_timeout_s, vm_wall_ms)
            finally:
                self._close_gpu_vm(vm, gpu)
            total_ms = (time.monotonic() - start) * 1000
            assert vm is not None
            artifact_digest = vm.artifact_digest
            if not isinstance(artifact_digest, str) or not _HEX64_RE.fullmatch(artifact_digest):
                raise _HTTPError(502, "invalid VM artifact digest")
            if timed_out or result is None:
                exit_code, stdout, stderr, fc_rc = 124, "", "verifier timed out", 124
                timed_out = True
            else:
                exit_code, stdout, stderr, fc_rc = (
                    result.exit_code,
                    result.stdout,
                    result.stderr,
                    0,
                )
                vm_wall_ms = max(vm_wall_ms, result.elapsed_ms)
            tags = detect_telemetry_anomalies(
                collector.telemetry, vm_wall_ms=vm_wall_ms, verdict_passed=exit_code == 0
            )
            telemetry = collector.telemetry.model_copy(update={"anomalies": tags})
            measured_guest_uid = (
                result.guest_uid if result is not None else getattr(vm, "guest_uid", None)
            )
            if type(measured_guest_uid) is not int:
                raise _HTTPError(502, "missing measured guest_uid")
            try:
                receipt = RunReceipt(
                    host_telemetry=telemetry,
                    run_id=vm.vm_id,
                    node=self.node,
                    exit_code=exit_code,
                    stdout=stdout,
                    stderr=stderr,
                    vm_wall_ms=vm_wall_ms,
                    total_ms=max(total_ms, vm_wall_ms),
                    timed_out=timed_out,
                    network_mode="none",  # _vm_isolation rejects any configured NIC
                    rootfs_read_only=root_read_only,
                    guest_uid=measured_guest_uid,
                    network_interfaces=nic_count,
                    firecracker_rc=fc_rc,
                )
            except ValidationError as exc:
                raise _HTTPError(502, "invalid runner receipt") from exc
            environment_digest = canonical_sha256(
                [
                    "jailed-verify-v1",
                    artifact_digest,
                    req.vcpus,
                    req.mem_mib,
                    req.work_mib,
                    *(["stage", self.stage_mib] if self.stage_mib else []),
                ]
            )
            patch_sha256 = hashlib.sha256(req.patch.encode("utf-8")).hexdigest()
            verify_cmd_sha256 = hashlib.sha256(req.verify_cmd.encode("utf-8")).hexdigest()
            security_acceptance = bool(vm.jailed and vm.teardown_clean)
            return {
                "node": self.node,
                "daemon_id": self.daemon_id,
                "environment_digest": environment_digest,
                "base_sha": base_sha,
                **binding,
                "patch_sha256": patch_sha256,
                "verify_cmd_sha256": verify_cmd_sha256,
                "runner_receipt": receipt.model_dump(),
                "host_telemetry": telemetry.model_dump(),
                "security_acceptance": security_acceptance,
                **self._sign_verify_reply(
                    req,
                    receipt=receipt,
                    environment_digest=environment_digest,
                    base_sha=base_sha,
                    mirror_tree_sha256=binding.get("mirror_tree_sha256"),
                    patch_sha256=patch_sha256,
                    verify_cmd_sha256=verify_cmd_sha256,
                    security_acceptance=security_acceptance,
                ),
            }
        finally:
            if req_mem or req_disk:
                self._release_resources(req_mem, req_disk)
            with self.lock:
                self.active_verifies -= 1
                if cpu is None:
                    self.capacity.release()
                else:
                    self.pins = self.pins.release(
                        cpu,
                        clean=not attempted
                        or (vm is not None and vm.teardown_clean)
                        or (vm is None and cpu in self.pool.take_swept_pins(frozenset({cpu}))),
                        timeout=attempted and timed_out,
                    )

    def _sign_verify_reply(
        self,
        req: _Verify,
        *,
        receipt: RunReceipt,
        environment_digest: str,
        base_sha: str | None,
        mirror_tree_sha256: str | None,
        patch_sha256: str,
        verify_cmd_sha256: str,
        security_acceptance: bool,
    ) -> dict[str, object]:
        """Sign the verify envelope and receipt payload when a request nonce is supplied."""
        if req.request_nonce is None:
            return {}
        stdout_sha256 = hashlib.sha256(receipt.stdout.encode("utf-8")).hexdigest()
        stderr_sha256 = hashlib.sha256(receipt.stderr.encode("utf-8")).hexdigest()
        observed = observe_verifier_output(
            receipt.stdout,
            exit_code=receipt.exit_code,
            timed_out=receipt.timed_out,
            command=req.verify_cmd,
            problem_id=req.problem_id,
            metric_key=req.metric_key,
            parse_mode=req.parse_mode,
            hostile=req.hostile_parent_nonce is not None,
            stderr=receipt.stderr,
            firecracker_rc=receipt.firecracker_rc,
            hostile_set_sha256=req.hostile_set_sha256,
        )
        receipt_payload = witness_receipt_signing_payload(
            daemon_id=self.daemon_id,
            run_id=receipt.run_id,
            request_nonce=req.request_nonce,
            base_sha=base_sha,
            patch_sha256=patch_sha256,
            command_sha256=verify_cmd_sha256,
            environment_digest=environment_digest,
            stdout_sha256=stdout_sha256,
            stderr_sha256=stderr_sha256,
            security_acceptance=security_acceptance,
            witness_outcome=observed.outcome,
            problem_id=req.problem_id,
            metric_value=observed.metric_value,
            metrics=observed.metrics,
            timing_samples_s=observed.timing_samples_s,
            warmup_samples_s=observed.warmup_samples_s,
            hostile_set_sha256=req.hostile_set_sha256,
            hostile_parent_nonce=req.hostile_parent_nonce,
        )
        envelope_payload = witness_envelope_signing_payload(
            node=self.node,
            daemon_id=self.daemon_id,
            run_id=receipt.run_id,
            request_nonce=req.request_nonce,
            base_sha=base_sha,
            patch_sha256=patch_sha256,
            verify_cmd_sha256=verify_cmd_sha256,
            environment_digest=environment_digest,
            stdout_sha256=stdout_sha256,
            stderr_sha256=stderr_sha256,
            exit_code=receipt.exit_code,
            timed_out=receipt.timed_out,
            network_mode=receipt.network_mode,
            rootfs_read_only=receipt.rootfs_read_only,
            guest_uid=receipt.guest_uid,
            network_interfaces=receipt.network_interfaces,
            firecracker_rc=receipt.firecracker_rc,
            security_acceptance=security_acceptance,
            receipt_payload_sha256=hashlib.sha256(receipt_payload).hexdigest(),
            mirror_tree_sha256=mirror_tree_sha256,
            problem_id=req.problem_id,
            metric_value=observed.metric_value,
        )
        out: dict[str, object] = {
            "request_nonce": req.request_nonce,
            "signer_pubkey_hex": self._witness_keypair.public_key_hex,
            "signature_hex": self._witness_keypair.sign(receipt_payload).hex(),
            "envelope_signature_hex": self._witness_keypair.sign(envelope_payload).hex(),
        }
        if req.problem_id is not None:
            out["problem_id"] = req.problem_id
        if observed.metric_value is not None:
            out["signed_metric_value"] = observed.metric_value
        public = req.public_receipt
        if public is not None:
            reason = "projection_failed"
            try:
                signer = self._public_signer
                if signer is None:
                    raise ValueError("invalid public identity")
                payload = project_from_witness_fields(
                    {
                        "node": self.node,
                        "daemon_id": self.daemon_id,
                        "run_id": receipt.run_id,
                        "base_sha": base_sha,
                        "patch_sha256": patch_sha256,
                        "verify_cmd_sha256": verify_cmd_sha256,
                        "request_nonce": req.request_nonce,
                        "hostile_parent_nonce": req.hostile_parent_nonce,
                        "witness_outcome": observed.outcome,
                        "exit_code": receipt.exit_code,
                        "timed_out": receipt.timed_out,
                        "network_mode": receipt.network_mode,
                        "rootfs_read_only": receipt.rootfs_read_only,
                        "guest_uid": receipt.guest_uid,
                        "network_interfaces": receipt.network_interfaces,
                        "firecracker_rc": receipt.firecracker_rc,
                        "security_acceptance": security_acceptance,
                        "issued_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    },
                    node_alias=signer.alias,
                    key_id=signer.key_id,
                    fact_id=public.fact_id,
                    attempt_public_id=public.attempt_public_id,
                    dvr_manifest_sha256=public.dvr_manifest_sha256,
                )
                reason = "signing_failed"
                signed = sign_public_witness_receipt(
                    payload, seed=self._witness_keypair.seed, key_id=signer.key_id
                )
                reason = "private_identifier"
                _check_public_labels(
                    self.node,
                    signed.node_alias,
                    signed.key_id,
                    self.daemon_id,
                    receipt.run_id,
                    labels=(signed.attempt_public_id, signed.fact_id, signed.request_nonce),
                    dvr_manifest_sha256=signed.dvr_manifest_sha256,
                )
                reason = "signing_failed"
                wire = canonical_public_receipt_bytes(signed)
                reason = "self_check_failed"
                verify_public_witness_receipt(
                    wire, signer.ring, require_sealed=True, expected_request_nonce=req.request_nonce
                )
                out["public_receipt"] = wire.decode("ascii")
            except Exception as exc:
                # Execution and private signing already succeeded. Never export
                # a partial record or include exception details in the log.
                logging.getLogger(__name__).warning(
                    "public receipt withheld: %s %s", reason, type(exc).__name__
                )
                out.update(public_receipt=None, public_receipt_error=reason)
        return out

    @staticmethod
    def _jailed_setup(vm: FirecrackerInteractiveSession, setup: str, timeout_s: int) -> int:
        """Apply the staged patch as its own checked guest command; return the verifier budget.

        Setup never shares an exit status with the verifier: a failed or timed-out apply
        (stale context, unwritable index, leftover patch file) is a worker error, never a
        verifier FAIL. Otherwise the Witness would read a hostile-mutant setup failure as
        the expected mutant rejection. The verifier gets only the remaining budget.
        """
        setup_start = time.monotonic()
        try:
            res = vm.exec(f"bash -c {shlex.quote(setup)}", cwd="/work/repo", timeout_s=timeout_s)
        except GuestTimeoutError as exc:
            raise _HTTPError(504, "jailed verify setup timed out") from exc
        setup_s = time.monotonic() - setup_start
        if _guest_timed_out(res, timeout_s, setup_s * 1000):
            raise _HTTPError(504, "jailed verify setup timed out")
        if res.exit_code != 0:
            raise _HTTPError(500, "jailed verify setup failed")
        # Round setup up so setup plus verifier never exceeds the requested budget.
        remaining = timeout_s - math.ceil(setup_s)
        if remaining < 1:
            raise _HTTPError(504, "jailed verify setup exhausted the timeout budget")
        return remaining

    def _guest_op(self, sid: str, action: str, raw: bytes) -> dict[str, object]:
        """Run exec or diff through the controller, waking the session first if needed."""
        controller = self.hibernation
        assert controller is not None
        # Reject a bad request before it can wake anything.
        req = _Exec.model_validate_json(raw) if action == "exec" else None
        if req is not None:
            self._check_limits(req)
        vm = controller.begin_op(sid)
        lost = False
        gpu: GpuLease | None = None
        try:
            with self.lock:
                slot = self.sessions.get(sid)
                gpu = slot.gpu if slot else None
            if req is None:
                payload = vm.git_diff()
            else:
                start = time.monotonic()
                result = vm.exec(self._gpu_command(gpu, req.cmd), req.cwd, req.timeout_s)
                if gpu and _guest_timed_out(
                    result, req.timeout_s, (time.monotonic() - start) * 1000
                ):
                    raise GuestTimeoutError("GPU session timed out")
                payload = cast(dict[str, object], result.model_dump())
        except BaseException as exc:
            lost = isinstance(exc, GuestTimeoutError) or gpu is not None
            raise
        finally:
            controller.end_op(sid, lost=lost)
        return {**payload, "hibernation": controller.session_view(sid)}

    def _delete(self, sid: str, *, expired: bool = False, idle_only: bool = False) -> None:
        with self.lock:
            slot = self.sessions.get(sid)
            if not slot or (expired and time.monotonic() - slot.touched < self.idle_seconds):
                if expired or idle_only:
                    return
                raise _HTTPError(404, "unknown session")
            if not slot.lock.acquire(False):
                if expired or idle_only:
                    return
                raise _HTTPError(409, "session busy")
            del self.sessions[sid]
        try:
            self._close_gpu_vm(slot.vm, slot.gpu)
        finally:
            slot.lock.release()
            self._release_session()

    def _reap(self) -> None:
        interval = min(5, self.idle_seconds / 2)
        delay = interval
        while not self.stop_event.wait(delay):
            try:
                self._reap_once()
                delay = interval
            except Exception as exc:
                logging.getLogger(__name__).warning("worker poll failed: %s", type(exc).__name__)
                delay = min(30, delay * 2)

    def _reap_once(self) -> None:
        with self.lock:
            # The hibernation controller expires its own sessions.
            ids = list(self.sessions) if self.hibernation is None else []
        for sid in ids:
            try:
                self._delete(sid, expired=True)
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "expired VM cleanup failed: %s", type(exc).__name__
                )
        self.pool.reclaim_quarantined_uids()
        with self.lock:
            if self.pins.quarantine:
                for cpu in self.pool.take_swept_pins(self.pins.quarantine):
                    self.pins = self.pins.sweep(cpu, empty=True)
        if self.hibernation is not None and not self.stop_event.is_set():
            # Never hold daemon.lock or pool.lock across hibernation sweep or orphan reaping.
            self.hibernation.request_sweep()

        if self.ticket_enforcer:
            enforcer = self.ticket_enforcer
            try:
                poll = enforcer.pool.submit(enforcer.poll)
                self._ticket_poll = poll
                while not poll.done():
                    if self.stop_event.wait(0.025):
                        poll.cancel()
                        return
                poll.result()
            except Exception:
                # Ticket failures must not back off unrelated VM reclamation.
                logging.getLogger(__name__).exception("ticket poll failed")

    def _drain_thin(self, pool: DmThinPool, deadline: float) -> None:
        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        try:
            if self.maintenance.is_alive():
                self.maintenance.join(timeout=remaining())
            if not self.maintenance.is_alive() and remaining():
                with maintenance_budget(remaining()):
                    pool.sweep()
        except TimeoutError:
            logging.getLogger(__name__).warning("final thin sweep deadline reached")
        finally:
            # No daemon lock held here. The deadline limits caller wait, not ownership.
            if self.maintenance.is_alive():
                self.maintenance.join()
            pool.close(timeout=None)

    def _maintain_thin(self) -> None:
        assert self.thin is not None
        pool, _ = self.thin
        pool.set_maintenance_thread(threading.get_ident())
        delay = self.thin_interval
        while not self.stop_event.wait(delay):
            try:
                try:
                    with maintenance_budget():
                        pool.sweep()
                except TimeoutError:
                    logging.getLogger(__name__).warning("thin sweep deadline reached")
                if self.stop_event.is_set():
                    return
                self._refresh_thin_health()
                delay = self.thin_interval
            except Exception:
                delay = min(30, delay * 2)
                logging.getLogger(__name__).exception("thin maintenance failed")
                self._thin_status = {
                    **self._thin_status,
                    "thin_pool_offline": True,
                    "thin_pool_high_watermark": True,
                }

    def _thin_health(self) -> dict[str, object]:
        # Never wait for dmsetup or its lock on the HTTP thread.
        return self._thin_status.copy() if self.thin else {}

    def _refresh_thin_health(self) -> None:
        thin = self.thin
        if thin is None:
            return
        pool, base = thin
        with maintenance_budget(2), pool.maintenance_lock():
            try:
                status = pool.dm("status", pool.pool)
                high = pressure(status, pool.config)
                meta, data = status.split()[4:6]
                offline = False
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                high = offline = True
                meta = data = None
            # Quarantined children may keep old bases pinned until a later sweep.
            for device in tuple(self._orphans):
                if not pool.state.get(device).refs:
                    pool.release(device)
                    self._orphans.remove(device)
            self._thin_status = {
                "thin_pool_enabled": True,
                "thin_pool_bases": sum(
                    not d.parent and d.phase == "ready" for d in pool.state.devices
                ),
                "thin_pool_metadata_blocks": meta,
                "thin_pool_data_blocks": data,
                "thin_pool_offline": offline,
                "thin_pool_high_watermark": high,
                "thin_pool_work_mib": pool.sizes[base] // 2048,
                "thin_pool_active": sum(
                    bool(d.parent) and d.phase not in RETIRING for d in pool.state.devices
                ),
                "thin_pool_quarantined": sum(d.phase in RETIRING for d in pool.state.devices),
            }

    def _storage_health(self) -> dict[str, object]:
        # Labels only: never publish host paths. Thin usage reuses the cached status.
        thin = self._thin_health()
        # A failed maintenance pass keeps the last block counters, which are then stale.
        usage = (
            None
            if thin.get("thin_pool_offline")
            else thin_usage_from_blocks(
                thin.get("thin_pool_data_blocks"), thin.get("thin_pool_metadata_blocks")
            )
        )
        return probe_storage(
            {"root": Path("/"), "persist": self.repo_root, "ramdisk": self.pool.ramdisk},
            thin_pool=usage,
        ).to_dict()

    def _gc(self, req: _Gc) -> dict[str, object]:
        if self.stop_event.is_set():
            raise _HTTPError(503, "worker stopping")
        if not self._gc_lock.acquire(blocking=False):
            raise _HTTPError(409, "gc already running")
        try:
            protected = [self.repo_root]
            if self.thin_config is not None:
                protected.append(self.thin_config[0].journal)
            report = self.pool.sweep_scratch(
                dry_run=req.dry_run, min_age_s=req.min_age_s, protected=protected
            )
        finally:
            self._gc_lock.release()
        return {
            "ok": not report.errors,
            "node": self.node,
            "daemon_id": self.daemon_id,
            "report": report.to_dict(),
            "storage_health": self._storage_health(),
        }

    def _health(self) -> dict[str, object]:
        _, ram_free_mib = _read_meminfo_mib()
        # A missing or unreadable ramdisk has no usable space, but health must still answer.
        try:
            _, ramdisk_free_mib = _statvfs_mib(self.pool.ramdisk)
        except OSError:
            ramdisk_free_mib = 0
        try:
            snapshots_cached = self.pool.cached()
        except OSError:
            snapshots_cached = []
        with self.lock:
            count = len(self.sessions)
            verifies = self.active_verifies
            slots = len(self.pins.pins) or (1 if self.exclusive_verify else self.max_sessions)
            free = max(0, slots - verifies - self._admitted_sessions)
            if self.exclusive_verify and self._admitted_sessions:
                free = 0
            snapshot = self.pins.health(self.cores[1:], slots, free)
            free_cap = max(0, self.max_sessions - self._admitted_sessions - verifies)
            if self.exclusive_verify:
                free_cap = min(free_cap, free, cast(int, snapshot["available_verify_slots"]))
        gpu = (
            self.gpu_pool.health_snapshot(min_vram_mib=self.gpu_min_vram_mib)
            if self.gpu_pool
            else {}
        )
        active = cast(int, gpu.get("active_gpu_slots", count))
        # Poller computes free slots by subtraction. Exclude quarantined and undersized GPUs.
        maximum = self.max_sessions
        if gpu:
            active = min(active, self.max_sessions)
            maximum = min(
                self.max_sessions, active + min(free_cap, cast(int, gpu["available_gpu_slots"]))
            )
        try:
            host_pressure = sample_host_pressure().to_dict()
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "host pressure sampling failed: %s", type(exc).__name__
            )
            host_pressure = HostPressureSnapshot(available=False).to_dict()
        hibernation: dict[str, object] = {}
        if self.hibernation is not None:
            capacity = self._hibernation_health(self.hibernation, verifies, free_cap)
            hibernation = {"hibernation_enabled": True, "hibernation_v1": capacity}
            # Old coordinators see only starts this worker would admit right now.
            active = maximum - min(maximum - active, cast(int, capacity["admissible_new"]))
        return {
            **gpu,
            "hardware": self.hardware,
            "tags": self.tags,
            "max_slots": maximum,
            "active_slots": active,
            "witness_only": self.exclusive_verify,
            "draining": self.stop_event.is_set(),
            "ok": True,
            "node": self.node,
            "daemon_id": self.daemon_id,
            "witness_pubkey_hex": self._witness_keypair.public_key_hex,
            "build_sha": self.build_sha,
            "vcpus": os.cpu_count() or 1,
            "ram_free_mib": ram_free_mib,
            "ramdisk_free_mib": ramdisk_free_mib,
            "active_sessions": count,
            "active_verifies": verifies,
            **snapshot,
            **self._thin_health(),
            "free_verify_slots": snapshot["available_verify_slots"],
            "host_cpus": self.cores[0] if self.cores else [],
            "exclusive_verify": self.exclusive_verify,
            "jailed_verify": bool(self.jailed_verify),
            "pmu_enabled": bool(self.enable_pmu),
            "max_sessions": self.max_sessions,
            "snapshots_cached": snapshots_cached,
            "host_pressure": host_pressure,
            "storage_health": self._storage_health(),
            **hibernation,
        }

    def _hibernation_health(
        self,
        controller: HibernationController[FirecrackerInteractiveSession],
        verifies: int,
        free_cap: int,
    ) -> dict[str, object]:
        tiers: dict[str, int] = {}
        tier_roots: list[tuple[str, Path | None]] = [
            ("ram_tmpfs", self.pool.ramdisk),
            ("nvme", self._nvme_root),
        ]
        if self._checkpoint_root is not None and self._checkpoint_root != self.pool.ramdisk:
            tier_roots.insert(1, ("checkpoint_tmpfs", self._checkpoint_root))
        for name, root in tier_roots:
            if root is not None:
                try:
                    st = os.statvfs(root)
                    tiers[name] = st.f_bavail * st.f_frsize
                except OSError:
                    tiers[name] = 0
        capacity = controller.health(tiers)
        if self._runtime is not None and not self._guest_checkpoint_ready:
            capacity["checkpoint_enabled"] = False
        with self.lock:
            try:
                projected = self._projected_mount_used_pct_locked()
            except OSError:
                projected = 100.0
        if projected is not None:
            policy = controller.config.pressure
            pressure_view = cast(dict[str, object], capacity["pressure"])
            pressure_view["ramdisk_projected_used_pct"] = projected
            if projected >= policy.ramdisk_admission_stop_used_pct:
                capacity["admissible_new"] = 0
            if projected >= policy.ramdisk_hard_freeze_used_pct:
                capacity["pressure_mode"] = pressure_view["mode"] = "hard_freeze"
                reasons = cast(list[str], pressure_view["hard_freeze_reasons"])
                if "ramdisk_hard_freeze_watermark" not in reasons:
                    reasons.append("ramdisk_hard_freeze_watermark")
        # Verifies share the physical slots but never belong to the controller. It already
        # subtracts them from admissible_new, after holding back slots for wakes.
        capacity["active_exec_slots"] = min(
            self.max_sessions, cast(int, capacity["active_exec_slots"]) + verifies
        )
        capacity["admissible_new"] = min(cast(int, capacity["admissible_new"]), free_cap)
        return capacity

    def _route(self, method: str, path: str, raw: bytes) -> dict[str, object]:
        if (method, path) == ("GET", "/v1/health"):
            return self._health()
        if self.ticket_enforcer:
            raise _HTTPError(403, "protected worker")
        if (method, path) == ("POST", "/v1/sessions"):
            try:
                request = _Create.model_validate_json(raw)
            except ValidationError as exc:
                if any(
                    isinstance(error.get("ctx", {}).get("error"), _SeedRejected)
                    or error["loc"] == ("seed_patch_sha256",)
                    for error in exc.errors()
                ):
                    raise _HTTPError(400, "seed patch rejected") from exc
                raise
            return self._create(request)
        if (method, path) == ("POST", "/v1/verify"):
            return self._verify(_Verify.model_validate_json(raw))
        if (method, path) == ("POST", "/v1/gc"):
            return self._gc(_Gc.model_validate_json(raw or b"{}"))
        actions = "exec|diff" if self.hibernation is None else "exec|diff|think"
        match = re.fullmatch(rf"/v1/sessions/([0-9a-f]{{32}})(?:/({actions}))?", path)
        if not match:
            raise _HTTPError(404, "unknown endpoint")
        sid, action = match.groups()
        if self.hibernation is not None:
            if method == "DELETE" and not action:
                self.hibernation.delete(sid)
                return {"ok": True, "session_id": sid}
            if method != "POST" or not action:
                raise _HTTPError(404, "unknown endpoint")
            if action != "think":
                return self._guest_op(sid, action, raw)
            hint = _Think.model_validate_json(raw)
            return self.hibernation.think(
                sid,
                tenant=self._tenant,
                phase=ThinkPhase(hint.phase),
                turn_seq=hint.turn_seq,
                lease_epoch=hint.lease_epoch,
                request_id=hint.request_id,
                expected_wait_ms=hint.expected_wait_ms,
            )
        if method == "DELETE" and not action:
            self._delete(sid)
            return {"ok": True, "session_id": sid}
        if method != "POST" or action not in ("exec", "diff"):
            raise _HTTPError(404, "unknown endpoint")
        with self.lock:
            slot = self.sessions.get(sid)
            if not slot:
                raise _HTTPError(404, "unknown session")
            if not slot.lock.acquire(False):
                raise _HTTPError(409, "session busy")
        evicted_on_fault = False
        executing = False
        try:
            if action == "diff":
                executing = True
                return slot.vm.git_diff()
            req = _Exec.model_validate_json(raw)
            self._check_limits(req)
            executing = True
            start = time.monotonic()
            result = slot.vm.exec(self._gpu_command(slot.gpu, req.cmd), req.cwd, req.timeout_s)
            if slot.gpu and _guest_timed_out(
                result, req.timeout_s, (time.monotonic() - start) * 1000
            ):
                raise GuestTimeoutError("GPU session timed out")
            return result.model_dump()
        except BaseException as exc:
            if not isinstance(exc, GuestTimeoutError) and not (slot.gpu and executing):
                raise
            with self.lock:
                if self.sessions.get(sid) is slot:
                    del self.sessions[sid]
                    evicted_on_fault = True
            self._close_gpu_vm(slot.vm, slot.gpu)
            raise
        finally:
            with self.lock:
                slot.touched = time.monotonic()
                slot.lock.release()
            if evicted_on_fault:
                self._release_session()
            elif self.stop_event.is_set():
                self._delete(sid, idle_only=True)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def handle(self) -> None:
                # Inactivity timeouts alone do not bound a trickle of header/body bytes.
                def expire() -> None:
                    with contextlib.suppress(OSError):
                        self.connection.shutdown(socket.SHUT_RDWR)

                self.read_deadline = threading.Timer(15, expire)
                self.read_deadline.start()
                try:
                    sock = self.connection
                    if isinstance(sock, ssl.SSLSocket):
                        with owner.lock:
                            if owner.stop_event.is_set():
                                return
                            owner.handshakes.add(sock)
                        try:
                            sock.settimeout(10)
                            sock.do_handshake()
                        except OSError:
                            return
                        finally:
                            with owner.lock:
                                owner.handshakes.discard(sock)
                    super().handle()
                finally:
                    self.read_deadline.cancel()
                    self.read_deadline.join()

            def log_message(self, format: str, *args: object) -> None:
                pass

            def respond(self) -> None:
                code = 200
                retry_after: int | None = None
                try:
                    if not hmac.compare_digest(
                        self.headers.get("X-Swarmlab-Worker-Token", "").encode("utf-8"),
                        owner.token,
                    ):
                        raise _HTTPError(401, "unauthorized")
                    if self.headers.get_all("Transfer-Encoding"):
                        raise _HTTPError(400, "invalid framing")
                    cl_headers = self.headers.get_all("Content-Length") or []
                    if len(cl_headers) > 1:
                        raise _HTTPError(400, "invalid framing")
                    if cl_headers:
                        raw_cl = cl_headers[0]
                        if not _ASCII_DECIMAL_RE.fullmatch(raw_cl):
                            raise _HTTPError(400, "invalid framing")
                        size = int(raw_cl, 10)
                    else:
                        size = 0
                    if not 0 <= size <= 2 << 20:
                        raise _HTTPError(413, "invalid request size")
                    body = self.rfile.read(size)
                    if len(body) != size:
                        raise _HTTPError(400, "incomplete request")
                    self.read_deadline.cancel()
                    protected = owner.ticket_enforcer
                    if protected and (self.command, self.path) == ("POST", "/v1/verify"):
                        try:
                            payload = protected.verify(body, self.connection)
                        except (ValueError, TypeError, KeyError, AttributeError) as exc:
                            raise _HTTPError(403, "ticket rejected") from exc
                    else:
                        payload = owner._route(self.command, self.path, body)
                except _HTTPError as exc:
                    code, payload = exc.code, {"error": str(exc)}
                except HibernationRejected as exc:
                    code, payload = exc.code, {"error": exc.reason}
                    if exc.error_code is not None:
                        payload["error_code"] = exc.error_code
                    retry_after = exc.retry_after_s
                except GuestTimeoutError:
                    logging.getLogger(__name__).exception(
                        "worker 504 %s %s", self.command, self.path.partition("?")[0]
                    )
                    code, payload = 504, {"error": "guest execution timed out"}
                except (GuestTransportError, MirrorError):
                    logging.getLogger(__name__).exception(
                        "worker 502 %s %s", self.command, self.path.partition("?")[0]
                    )
                    code, payload = 502, {"error": "upstream guest or mirror failure"}
                except (ValidationError, ValueError):
                    code, payload = 400, {"error": "invalid request"}
                except Exception:
                    logging.getLogger(__name__).exception(
                        "worker 503 %s %s", self.command, self.path.partition("?")[0]
                    )
                    code, payload = 503, {"error": "worker operation failed"}
                data = json.dumps(payload, allow_nan=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if retry_after is not None:
                    self.send_header("Retry-After", str(retry_after))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = respond

        return Handler


class _SessionHost:
    """Charge thawed sessions and captures against the same slot, memory and mount limits."""

    def __init__(self, daemon: ClusterWorkerDaemon) -> None:
        self._daemon = daemon

    def reserve(self, sid: str, template: FirecrackerInteractiveSession) -> None:
        self._daemon.reserve_thaw(sid, template)

    def attach(self, sid: str, vm: FirecrackerInteractiveSession) -> None:
        self._daemon.attach_thaw(sid, vm)

    def cancel(self, sid: str) -> None:
        self._daemon.cancel_thaw(sid)

    def release(self, sid: str) -> None:
        self._daemon.release_resident(sid)

    def reserve_capture(self, sid: str, capture_bytes: int) -> None:
        self._daemon.reserve_capture(sid, capture_bytes)

    def release_capture(self, sid: str) -> None:
        self._daemon.release_capture(sid)

    def capture_hard_frozen(self) -> bool:
        return self._daemon.capture_hard_frozen()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18910)
    parser.add_argument("--allow-insecure-wildcard", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=Path("/srv/persist/repos"))
    parser.add_argument("--allow-repo-url", action="append", default=[])
    parser.add_argument(
        "--gateway-port",
        type=int,
        default=18900,
        help="host loopback port for guest inference streams",
    )
    parser.add_argument(
        "--exclusive-verify",
        action="store_true",
        help="Exclude other verifies and sessions during replay on this daemon.",
    )
    parser.add_argument(
        "--mem-overhead-mib",
        type=int,
        default=256,
        help="Extra RAM reserved per VM in MiB (default: 256)",
    )
    parser.add_argument(
        "--verify-slots",
        type=int,
        help="Pinned one-vCPU exclusive jailed replays, independent of max-sessions",
    )
    parser.add_argument("--max-mem-mib", type=int, default=8192)
    parser.add_argument("--max-timeout-s", type=int, default=1800)
    parser.add_argument(
        "--stage-mib",
        type=int,
        default=0,
        help="Private commit.golf ext4 per jailed verification (0 disables)",
    )
    parser.add_argument("--max-sessions", type=int, default=4)
    parser.add_argument("--idle-seconds", type=int, default=600)
    parser.add_argument("--ramdisk", type=Path, default=RAMDISK)
    parser.add_argument(
        "--rootfs",
        type=Path,
        default=None,
        help="Read-only guest rootfs ext4 image path (default: <ramdisk>/flashprove-rootfs.ext4).",
    )
    parser.add_argument(
        "--kernel",
        type=Path,
        default=None,
        help="Uncompressed guest kernel (vmlinux) for every VM of this worker. Needs "
        "--kernel-sha256 (default: <ramdisk>/vmlinux-6.1.102).",
    )
    parser.add_argument("--kernel-sha256", default=None, help="Required digest of --kernel.")
    parser.add_argument(
        "--patch-path",
        action="append",
        default=None,
        help="Allowed patch path pattern (repeat). Defaults to the FlashProve allowlist.",
    )
    parser.add_argument(
        "--frozen-path",
        action="append",
        default=None,
        help="Frozen path pattern (repeat). Defaults to the FlashProve frozen list.",
    )
    parser.add_argument(
        "--max-staging-mib",
        type=int,
        default=256,
        help=f"Per-checkout staging budget in MiB (1..{MAX_STAGING_MIB}).",
    )
    parser.add_argument(
        "--max-staging-files",
        type=int,
        default=65536,
        help=f"Per-checkout staging file count budget (1..{MAX_STAGING_FILES}).",
    )
    parser.add_argument(
        "--runner-work-mib",
        action="store_true",
        help="Forward the /v1/verify work_mib to the one-shot runner as --work-mib.",
    )
    parser.add_argument(
        "--jailed-verify",
        action="store_true",
        help="Run /v1/verify in a fresh jailed microVM from the session pool instead of the "
        "unjailed one-shot runner.",
    )
    parser.add_argument(
        "--witness-key-file",
        type=Path,
        default=None,
        help="Path to a 32-byte or 64-hex Ed25519 seed file for signing Witness verify replies "
        f"(defaults to ${_WITNESS_KEY_FILE_ENV} or an ephemeral per-daemon keypair).",
    )
    parser.add_argument(
        "--witness-node-alias",
        default=os.environ.get("SWARMLAB_WITNESS_NODE_ALIAS") or None,
        help="Public node alias for opt-in Witness receipts (requires key file and key ID).",
    )
    parser.add_argument(
        "--witness-key-id",
        default=os.environ.get("SWARMLAB_WITNESS_KEY_ID") or None,
        help="Pinned public Witness key ID (requires key file and node alias).",
    )
    parser.add_argument(
        "--enable-pmu",
        action="store_true",
        help="Sample PMU counters with perf_event_open during jailed verifies. Off by default so "
        "scored verifies avoid 1 ms counter multiplexing overhead; cgroup and PSI telemetry "
        "remains active.",
    )
    parser.add_argument(
        "--enable-hibernation",
        action="store_true",
        help="Accept think hints and report hibernation_v1. Without --checkpoint-root, runs "
        "hints-only with no extra logical capacity.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Private 0700 tmpfs directory <ramdisk>/checkpoints for local snapshots.",
    )
    parser.add_argument(
        "--hibernation-manifest",
        type=Path,
        default=None,
        help="Pinned JSON manifest with kernel, rootfs, firecracker, versions, and "
        "privileged_reseed_helper digests.",
    )
    parser.add_argument(
        "--sleep-slots",
        type=int,
        default=None,
        help="Explicit hibernated session slot cap (required when --checkpoint-root is set).",
    )
    parser.add_argument(
        "--logical-limit",
        type=int,
        default=None,
        help="Hard cap on total logical sessions (active + hibernated + waking + quarantined). "
        "Must be at least --max-sessions.",
    )
    parser.add_argument(
        "--checkpoint-required",
        action="store_true",
        help="Fail startup if checkpoint root, pinned manifest, tmpfs, sampler, or "
        "reconciliation fail.",
    )
    parser.add_argument(
        "--checkpoint-capacity-mib",
        type=int,
        default=None,
        help="Optional SnapshotStore total capacity cap in MiB.",
    )
    parser.add_argument("--require-ticket", action="store_true")
    parser.add_argument("--ticket-config", type=Path)
    parser.add_argument("--thin-pool")
    parser.add_argument("--thin-journal", type=Path)
    parser.add_argument(
        "--thin-base",
        type=int,
        help="empty ext4 ID (exact size for empty sessions); dedicated pool, all other bases disposable; repo work_mib 32..4096",
    )
    parser.add_argument("--hardware", default="cpu_firecracker")
    parser.add_argument("--worker-tag", action="append", default=[])
    parser.add_argument("--gpu-min-vram-mib", type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--gpu-discover", action="store_true")
    group.add_argument(
        "--gpu-devices",
        help="Comma-separated indices or index:uuid:name:vram_mib[:compute_cap[:pci_bus_id]]. Provides guest visibility selectors, not device passthrough.",
    )
    args = parser.parse_args(argv)
    gpu_pool = None
    try:
        if args.gpu_discover:
            gpu_pool = GpuSlotPool(discover_nvidia_gpus())
        elif args.gpu_devices is not None:
            gpu_pool = GpuSlotPool(parse_gpu_device_specs([args.gpu_devices]))
        _validate_inventory(args.hardware, tuple(args.worker_tag), gpu_pool, args.gpu_min_vram_mib)
    except (GpuDiscoveryError, ValueError) as exc:
        parser.error(str(exc))
    thin_config = None
    if any(v is not None for v in (args.thin_pool, args.thin_journal, args.thin_base)):
        if (
            not args.thin_pool
            or not args.thin_journal
            or not args.thin_journal.is_absolute()
            or not args.thin_base
            or args.thin_base < 1
        ):
            parser.error("require --thin-pool, absolute --thin-journal and positive --thin-base")
        try:
            thin_config = (ThinPoolConfig(args.thin_pool, args.thin_journal), args.thin_base)
        except ValueError as exc:
            parser.error(str(exc))
    if args.mem_overhead_mib < 0:
        parser.error("--mem-overhead-mib must be nonnegative")
    checkpoint_flags_used = any(
        v is not None and v is not False
        for v in (
            args.checkpoint_root,
            args.hibernation_manifest,
            args.sleep_slots,
            args.logical_limit,
            args.checkpoint_required,
            args.checkpoint_capacity_mib,
        )
    )
    if checkpoint_flags_used and not args.enable_hibernation:
        parser.error("checkpoint/logical hibernation flags require --enable-hibernation")
    if args.enable_hibernation and (args.exclusive_verify or args.require_ticket):
        parser.error("--enable-hibernation cannot be used on a witness or ticketed worker")
    if args.checkpoint_required and args.checkpoint_root is None:
        parser.error("--checkpoint-required requires --checkpoint-root and --hibernation-manifest")
    if args.checkpoint_root is not None:
        if thin_config is not None:
            parser.error("--checkpoint-root cannot be combined with --thin-pool")
        if args.hibernation_manifest is None:
            parser.error("--checkpoint-root requires --hibernation-manifest")
        if args.sleep_slots is None or args.sleep_slots < 1:
            parser.error("--checkpoint-root requires explicit --sleep-slots >= 1")
        if args.checkpoint_capacity_mib is not None and args.checkpoint_capacity_mib < 1:
            parser.error("--checkpoint-capacity-mib must be >= 1")
        max_logical_upper = args.max_sessions + args.sleep_slots
    else:
        if args.hibernation_manifest is not None or args.checkpoint_capacity_mib is not None:
            parser.error(
                "--hibernation-manifest and --checkpoint-capacity-mib require --checkpoint-root"
            )
        if args.sleep_slots is not None and args.sleep_slots != 0:
            parser.error("--sleep-slots > 0 requires --checkpoint-root")
        max_logical_upper = args.max_sessions
    if (
        args.logical_limit is not None
        and not args.max_sessions <= args.logical_limit <= max_logical_upper
    ):
        parser.error(f"--logical-limit must be within {args.max_sessions}..{max_logical_upper}")
    enforcer = None
    if args.require_ticket and args.jailed_verify:
        parser.error("--jailed-verify cannot be combined with --require-ticket")
    if args.require_ticket:
        if not args.ticket_config:
            parser.error("--require-ticket needs --ticket-config")
        with args.ticket_config.open("rb") as source:
            info = os.fstat(source.fileno())
            if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
                parser.error("ticket config requires worker ownership and mode 0600")
            config = json.load(source)
        if "client_ca" not in config:
            parser.error("protected worker requires mTLS")
        enforcer = TicketEnforcer(config)
    if not 1 <= args.max_staging_mib <= MAX_STAGING_MIB:
        parser.error(f"--max-staging-mib must be within 1..{MAX_STAGING_MIB}")
    if not 1 <= args.max_staging_files <= MAX_STAGING_FILES:
        parser.error(f"--max-staging-files must be within 1..{MAX_STAGING_FILES}")
    if args.rootfs is not None:
        if not args.rootfs.is_absolute() or ".." in args.rootfs.parts:
            parser.error("--rootfs must be an absolute path without '..'")
        if args.rootfs.is_symlink() or not args.rootfs.is_file():
            parser.error("--rootfs must be an existing regular file, not a symlink")
        rootfs_path = args.rootfs
    else:
        rootfs_path = args.ramdisk / "flashprove-rootfs.ext4"
    if (args.kernel is None) != (args.kernel_sha256 is None):
        parser.error("--kernel and --kernel-sha256 must be used together")
    if args.kernel is not None:
        try:
            validate_kernel(args.kernel, args.kernel_sha256)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(f"--kernel: {exc}")
    patch_paths = tuple(cast(list[str], args.patch_path or [])) or DEFAULT_ALLOWED_PATHS
    frozen_paths = tuple(cast(list[str], args.frozen_path or [])) or DEFAULT_FROZEN_PATHS
    token = os.environ.get("SWARMLAB_WORKER_TOKEN", "")
    try:
        _validate_token(token)
    except ValueError:
        sys.stderr.write(
            f"Worker startup failed: SWARMLAB_WORKER_TOKEN must be set and at least {MIN_WORKER_TOKEN_BYTES} bytes.\n"
        )
        return 1
    pool = FirecrackerSnapshotPool(
        ramdisk=args.ramdisk,
        gateway_port=args.gateway_port,
        rootfs_path=rootfs_path,
        kernel_path=args.kernel or args.ramdisk / "vmlinux-6.1.102",
        kernel_sha256=args.kernel_sha256,
    )
    hibernation_config: HibernationConfig | None = None
    hibernation_runtime: HibernationRuntimeConfig | None = None
    if args.enable_hibernation:
        if args.checkpoint_root is not None:
            assert args.hibernation_manifest is not None
            assert args.sleep_slots is not None
            try:
                manifest = load_hibernation_manifest(args.hibernation_manifest)
            except ValueError as exc:
                parser.error(f"--hibernation-manifest: {exc}")
            hibernation_runtime = HibernationRuntimeConfig(
                checkpoint_root=args.checkpoint_root,
                manifest=manifest,
                sleep_slots=args.sleep_slots,
                logical_limit=args.logical_limit,
                checkpoint_required=bool(args.checkpoint_required),
                checkpoint_capacity_mib=args.checkpoint_capacity_mib,
            )
        else:
            hibernation_config = HibernationConfig(
                max_hibernated_session_slots=0,
                max_logical_sessions=args.logical_limit,
            )
    daemon = ClusterWorkerDaemon(
        args.host,
        args.port,
        token=token,
        thin_config=thin_config,
        ticket_enforcer=enforcer,
        allow_insecure_wildcard=args.allow_insecure_wildcard,
        pool=pool,
        backend=FirecrackerBackend(
            kernel_path=pool.kernel,
            kernel_sha256=pool.kernel_sha256,
            rootfs_path=pool.rootfs,
            artifact_cache=pool.artifact_cache,
        ),
        repo_root=args.repo_root,
        allowed_repo_urls=tuple(args.allow_repo_url),
        max_sessions=args.max_sessions,
        max_mem_mib=args.max_mem_mib,
        max_timeout_s=args.max_timeout_s,
        stage_mib=args.stage_mib,
        hardware=args.hardware,
        tags=tuple(args.worker_tag),
        gpu_pool=gpu_pool,
        gpu_min_vram_mib=args.gpu_min_vram_mib,
        mem_overhead_mib=args.mem_overhead_mib,
        idle_seconds=args.idle_seconds,
        patch_paths=patch_paths,
        frozen_paths=frozen_paths,
        max_staging_mib=args.max_staging_mib,
        max_staging_files=args.max_staging_files,
        runner_supports_work_mib=bool(args.runner_work_mib),
        jailed_verify=bool(args.jailed_verify),
        exclusive_verify=args.exclusive_verify,
        verify_slots=args.verify_slots,
        enable_pmu=bool(args.enable_pmu),
        hibernation_config=hibernation_config,
        hibernation_runtime=hibernation_runtime,
        witness_node_alias=args.witness_node_alias,
        witness_key_id=args.witness_key_id,
        witness_key_path=(
            args.witness_key_file
            if args.witness_key_file is not None
            else (
                Path(os.environ[_WITNESS_KEY_FILE_ENV])
                if os.environ.get(_WITNESS_KEY_FILE_ENV)
                else None
            )
        ),
    )
    stopped = threading.Event()

    def stop(_sig: int, _frame: FrameType | None) -> None:
        stopped.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        daemon.start()
        stopped.wait()
    finally:
        daemon.close()
        daemon.wait_closed()  # Keep executors usable until all cleanup returns.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
