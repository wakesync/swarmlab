"""OpenSwarm run specification and jailed Firecracker microVM runner (Layer 1A)."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from swarmlab.contracts.models import SandboxKind

from .protocol import ExecutionBackend, ExecutionOutput, ExecutionRequest

_SAFE_TOKEN_PREFIX_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_SLOT_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ENV_PASSTHROUGH = frozenset({"LANG", "LC_ALL", "TZ"})
_CANCEL_POLL_SECONDS = 0.5
# How long a stopped runner may spend deleting its microVM before SIGKILL.
_TERMINATE_GRACE_SECONDS = 15.0
# PATH of the host runner. os.defpath lacks /usr/local/bin (firecracker, jailer) and
# /usr/sbin (mke2fs). Every entry is a fixed system directory, never one from the caller.
HOST_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


_DIGEST_CACHE_MAX_ENTRIES = 32
_DigestCacheKey = tuple[str, int, int, int, int]
_DIGEST_CACHE: OrderedDict[_DigestCacheKey, str] = OrderedDict()
_DIGEST_CACHE_LOCK = threading.Lock()


def _digest_cache_key(path: Path) -> _DigestCacheKey:
    resolved = path.resolve(strict=True)
    st = resolved.stat()
    return (str(resolved), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


# One reusable buffer stands in for every hole. It is also the largest chunk.
ZERO_CHUNK = bytes(65536)
_SEEK_UNSUPPORTED = frozenset({errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP})


def _next_data(fd: int, offset: int, end: int) -> int:
    """Return where data starts at or after ``offset``, at most ``end``."""
    try:
        return min(os.lseek(fd, offset, os.SEEK_DATA), end)
    except OSError as exc:
        if exc.errno == errno.ENXIO:
            return end
        if exc.errno in _SEEK_UNSUPPORTED:
            # Unknown, so it has to be read.
            return offset
        raise


def _data_end(fd: int, offset: int) -> int:
    try:
        end = os.lseek(fd, offset, os.SEEK_HOLE)
    except OSError as exc:
        if exc.errno in _SEEK_UNSUPPORTED:
            return sys.maxsize
        raise
    # A plain read is right for a hole too, and always makes progress.
    return end if end > offset else offset + len(ZERO_CHUNK)


def _check_hole(fd: int, start: int, end: int) -> None:
    """Refuse a range that was used as zeros if it holds anything else by now.

    Timestamps and block counts cannot show this: a write into preallocated space within one
    clock tick changes neither. Cached zero pages may be reported as data, so compare bytes.
    """
    while (start := _next_data(fd, start, end)) < end:
        limit = min(_data_end(fd, start), end)
        while start < limit:
            chunk = os.pread(fd, min(len(ZERO_CHUNK), limit - start), start)
            if not chunk or not ZERO_CHUNK.startswith(chunk):
                raise RuntimeError("file changed while it was read")
            start += len(chunk)
    if os.fstat(fd).st_size < end:
        raise RuntimeError("file changed while it was read")


def read_sparse(fd: int) -> Iterator[bytes]:
    """Yield the whole content of a regular file without reading its holes.

    Each hole is checked after its zeros were used. Data written ahead of the reader is
    therefore never missed: it is read, or ``RuntimeError`` is raised.
    """
    offset = data_end = 0
    while True:
        if offset >= data_end:
            size = os.fstat(fd).st_size
            if offset >= size:
                # Only a read tells the end: the file may have grown, and procfs reports size 0.
                data_end = sys.maxsize
            elif (hole_end := _next_data(fd, offset, size)) > offset:
                start = offset
                while offset < hole_end:
                    chunk = ZERO_CHUNK[: hole_end - offset]
                    offset += len(chunk)
                    yield chunk
                _check_hole(fd, start, hole_end)
                continue
            else:
                data_end = _data_end(fd, offset)
        chunk = os.pread(fd, min(len(ZERO_CHUNK), data_end - offset), offset)
        if not chunk:
            return
        offset += len(chunk)
        yield chunk


def _sha256_file_uncached(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in read_sparse(handle.fileno()):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_file(path: Path) -> str:
    """SHA-256 a file, memoized by (resolved path, device, inode, mtime_ns, size).

    Multi-GiB rootfs images are hashed once per on-disk version instead of on every
    microVM boot. Any rewrite, replace, or resize changes the key and forces a rehash.
    The key is captured before and after hashing; if it moved mid-read the result is
    returned but not cached.
    """
    before = _digest_cache_key(path)
    with _DIGEST_CACHE_LOCK:
        cached = _DIGEST_CACHE.get(before)
        if cached is not None:
            _DIGEST_CACHE.move_to_end(before)
            return cached
    digest = _sha256_file_uncached(Path(before[0]))
    after = _digest_cache_key(path)
    if after == before:
        with _DIGEST_CACHE_LOCK:
            _DIGEST_CACHE[before] = digest
            _DIGEST_CACHE.move_to_end(before)
            while len(_DIGEST_CACHE) > _DIGEST_CACHE_MAX_ENTRIES:
                _DIGEST_CACHE.popitem(last=False)
    return digest


def clear_image_digest_cache() -> None:
    """Drop every memoized kernel/rootfs digest (host maintenance and tests)."""
    with _DIGEST_CACHE_LOCK:
        _DIGEST_CACHE.clear()


_SENSITIVE_ENV_KEY_RE = re.compile(
    r"(?i)(?:^|_)(?:API_?KEY|KEY|TOKEN|SECRET|PASS(?:WORD|WD)?|AUTH(?:ORIZATION)?|"
    r"CRED(?:ENTIAL)?S?|COOKIE|BEARER|PRIVATE|JWT|CERT|SIGNING|DSN|SESSION)(?:$|_)|"
    r"^(?:OPENAI|ANTHROPIC|GOOGLE|GEMINI|AWS|GITHUB|GH|HF|XAI|STRIPE|CLOUDFLARE|PERPLEXITY)_"
)

_SECRET_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PEM",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----[\s\S]*?"
            r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----"
        ),
    ),
    (
        "API_KEY",
        re.compile(
            r"(?:sk"
            r"-(?:ant-|proj-|[A-Za-z0-9_-]{16,})|"
            r"gh"
            r"[pousr]_[A-Za-z0-9]{12,}|"
            r"github"
            r"_pat_[A-Za-z0-9_]{12,}|"
            r"xox"
            r"[abprs]-[A-Za-z0-9-]{10,}|"
            r"AI"
            r"za[0-9A-Za-z_-]{20,}|"
            r"AK"
            r"IA[0-9A-Z]{16})"
        ),
    ),
    (
        "BEARER",
        re.compile(r"(?i)\bBearer\s+(?!swarmlab-slot-[A-Za-z0-9._-]+\b)[A-Za-z0-9._~+/=-]{8,}"),
    ),
)


def is_sensitive_env_key(key: str) -> bool:
    """Return True when an environment variable name looks credential-bearing."""
    return bool(_SENSITIVE_ENV_KEY_RE.search(key))


def scrub_credentials(text: str, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Deterministically redact credential-like strings from text."""
    scrubbed = text
    for secret in extra_secrets:
        if secret:
            scrubbed = scrubbed.replace(secret, "[REDACTED:SECRET]")
    for label, pattern in _SECRET_TEXT_PATTERNS:
        scrubbed = pattern.sub(f"[REDACTED:{label}]", scrubbed)
    return scrubbed


def compute_command_digest(command: tuple[str, ...]) -> str:
    """Compute canonical SHA-256 digest of a verifier command tuple."""
    payload = json.dumps(list(command), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_env_digest(env: Mapping[str, str]) -> str:
    """Compute canonical SHA-256 digest of a guest environment mapping."""
    payload = json.dumps(dict(sorted(env.items())), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_environment_digest(
    kind: SandboxKind,
    identity: str,
    command_digest: str,
    env_digest: str,
) -> str:
    """Compute canonical SHA-256 execution environment digest for a receipt."""
    payload = json.dumps(
        [kind.value, identity, command_digest, env_digest],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OpenSwarmRunnerConfig:
    """Configuration for jailed Firecracker microVM execution via OpenSwarm."""

    kernel_path: Path | None = None
    rootfs_path: Path | None = None
    expected_kernel_sha256: str | None = None
    expected_rootfs_sha256: str | None = None
    firecracker_bin: str = "firecracker"
    jailer_bin: str = "jailer"
    openswarm_bin: str = "openswarm"
    cpus: int = 2
    memory_mib: int = 2048
    chroot_base_dir: Path = Path("/srv/jailer")
    network_disabled: bool = True
    dummy_guest_token_prefix: str = "swarmlab-slot-"
    slot_id: str = "witness-0"
    jailer_uid: int = 65532
    jailer_gid: int = 65532
    max_output_bytes: int = 1024 * 1024
    sandbox_kind: Literal["firecracker", "docker", "apple", "process"] = "firecracker"
    verifier_command: tuple[str, ...] | None = None
    witness_command: tuple[str, ...] | None = None
    require_host_kvm: bool = True
    run_doctor_check: bool = True
    # PATH inside the guest. It must suit the rootfs image and is part of the env digest.
    guest_path: str = os.defpath
    # Time the runner gets beyond the command's own limit to boot and delete the VM.
    host_overhead_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not self.guest_path or "\0" in self.guest_path:
            raise ValueError("invalid guest_path")
        if not 0 < self.host_overhead_seconds <= 600:
            raise ValueError("host_overhead_seconds must be above 0 and at most 600")
        if self.cpus < 1 or self.cpus > 64:
            raise ValueError("cpus must be between 1 and 64")
        if self.memory_mib < 128 or self.memory_mib > 262144:
            raise ValueError("memory_mib must be between 128 and 262144")
        if self.max_output_bytes < 1024:
            raise ValueError("max_output_bytes must be at least 1024")
        if not _SAFE_TOKEN_PREFIX_RE.fullmatch(self.dummy_guest_token_prefix):
            raise ValueError("invalid dummy_guest_token_prefix")
        if not _SAFE_SLOT_ID_RE.fullmatch(self.slot_id):
            raise ValueError("invalid slot_id")
        if self.verifier_command is not None and len(self.verifier_command) == 0:
            raise ValueError("verifier_command cannot be empty")
        if self.witness_command is not None and len(self.witness_command) == 0:
            raise ValueError("witness_command cannot be empty")
        if self.expected_kernel_sha256 is not None and not _SHA256_HEX_RE.fullmatch(
            self.expected_kernel_sha256
        ):
            raise ValueError("expected_kernel_sha256 must be 64 lowercase hex chars")
        if self.expected_rootfs_sha256 is not None and not _SHA256_HEX_RE.fullmatch(
            self.expected_rootfs_sha256
        ):
            raise ValueError("expected_rootfs_sha256 must be 64 lowercase hex chars")

    def effective_verifier_command(self) -> tuple[str, ...] | None:
        """Return the explicitly configured verifier bridge command, or None."""
        if self.verifier_command is not None:
            return self.verifier_command
        return self.witness_command

    def dummy_guest_token(self, slot_id: str | None = None) -> str:
        """Build the non-secret dummy guest token for a worker slot."""
        chosen = self.slot_id if slot_id is None else slot_id
        if not _SAFE_SLOT_ID_RE.fullmatch(chosen):
            raise ValueError("invalid slot_id")
        return f"{self.dummy_guest_token_prefix}{chosen}"


@dataclass(frozen=True)
class MicroVMAttestation:
    """Structured attestation emitted by a jailed Firecracker witness runner."""

    attested_microvm: bool
    network_disabled: bool
    command_digest: str
    env_digest: str
    vm_id: str
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_seconds: float = 0.0
    cpus: int = 0
    memory_mib: int = 0
    kernel_sha256: str = ""
    rootfs_sha256: str = ""

    @classmethod
    def from_json(cls, raw_json: str) -> MicroVMAttestation:
        """Parse and strictly validate a JSON attestation payload."""
        parsed: object = json.loads(raw_json)
        if not isinstance(parsed, dict):
            raise ValueError("attestation payload must be a JSON object")
        data = cast(dict[str, object], parsed)

        def _req_bool(key: str) -> bool:
            val = data.get(key)
            if not isinstance(val, bool):
                raise ValueError(f"attestation field {key} must be bool")
            return val

        def _req_str(key: str) -> str:
            val = data.get(key)
            if not isinstance(val, str):
                raise ValueError(f"attestation field {key} must be str")
            return val

        def _req_int(key: str, default: int | None = None) -> int:
            val = data.get(key, default)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"attestation field {key} must be int")
            return val

        def _opt_float(key: str, default: float = 0.0) -> float:
            val = data.get(key, default)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"attestation field {key} must be number")
            return float(val)

        return cls(
            attested_microvm=_req_bool("attested_microvm"),
            network_disabled=_req_bool("network_disabled"),
            command_digest=_req_str("command_digest"),
            env_digest=_req_str("env_digest"),
            vm_id=_req_str("vm_id"),
            returncode=_req_int("returncode"),
            stdout=_req_str("stdout"),
            stderr=_req_str("stderr"),
            timed_out=_req_bool("timed_out") if "timed_out" in data else False,
            duration_seconds=_opt_float("duration_seconds", 0.0),
            cpus=_req_int("cpus", 0),
            memory_mib=_req_int("memory_mib", 0),
            kernel_sha256=_req_str("kernel_sha256"),
            rootfs_sha256=_req_str("rootfs_sha256"),
        )


def build_guest_env(
    request: ExecutionRequest,
    config: OpenSwarmRunnerConfig,
    *,
    slot_id: str | None = None,
) -> dict[str, str]:
    """Construct a credential-scrubbed guest environment with only a dummy token."""
    env: dict[str, str] = {}
    for key, value in sorted(request.env.items()):
        if key not in _SAFE_ENV_PASSTHROUGH:
            continue
        if is_sensitive_env_key(key):
            continue
        cleaned = scrub_credentials(value)
        if "[REDACTED:" in cleaned:
            continue
        env[key] = cleaned
    env["PATH"] = config.guest_path
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["SWARMLAB_NETWORK"] = "none"
    env["SWARMLAB_GUEST_TOKEN"] = config.dummy_guest_token(slot_id)
    return env


def verify_microvm_attestation(
    attestation: MicroVMAttestation,
    *,
    request: ExecutionRequest,
    config: OpenSwarmRunnerConfig,
    expected_command_digest: str,
    expected_env_digest: str,
    expected_vm_id: str | None = None,
) -> tuple[bool, str | None]:
    """Verify microVM attestation strictly; fail closed on any discrepancy."""
    if not config.network_disabled or not request.network_disabled:
        return False, "network isolation disabled in configuration or request"
    if not attestation.attested_microvm:
        return False, "runner reported attested_microvm=False"
    if not attestation.network_disabled:
        return False, "runner reported network_disabled=False"
    if not attestation.vm_id.strip():
        return False, "missing vm_id in attestation"
    if expected_vm_id is not None and not hmac.compare_digest(attestation.vm_id, expected_vm_id):
        return False, "vm_id mismatch in attestation"
    if not hmac.compare_digest(attestation.command_digest, expected_command_digest):
        return False, "command digest mismatch in attestation"
    if not hmac.compare_digest(attestation.env_digest, expected_env_digest):
        return False, "environment digest mismatch in attestation"
    if attestation.cpus < 1 or attestation.cpus > config.cpus:
        return False, "attested cpu count outside configured bounds"
    if attestation.memory_mib < 128 or attestation.memory_mib > config.memory_mib:
        return False, "attested memory_mib outside configured bounds"
    if not _SHA256_HEX_RE.fullmatch(attestation.kernel_sha256):
        return False, "missing or malformed kernel_sha256 in attestation"
    if not _SHA256_HEX_RE.fullmatch(attestation.rootfs_sha256):
        return False, "missing or malformed rootfs_sha256 in attestation"

    expected_kernel = config.expected_kernel_sha256
    if config.kernel_path is not None:
        if not config.kernel_path.is_file():
            if expected_kernel is None:
                return False, "configured kernel_path is missing or unreadable"
        else:
            try:
                file_kernel_sha = _sha256_file(config.kernel_path)
            except RuntimeError as exc:
                return False, f"configured kernel_path: {exc}"
            if expected_kernel is not None and not hmac.compare_digest(
                file_kernel_sha, expected_kernel
            ):
                return False, "configured kernel_path digest mismatches expected_kernel_sha256"
            expected_kernel = file_kernel_sha
    if expected_kernel is None:
        return (
            False,
            "expected kernel digest unavailable; configure kernel_path or expected_kernel_sha256",
        )
    if not hmac.compare_digest(attestation.kernel_sha256, expected_kernel):
        return False, "attested kernel_sha256 mismatch"

    expected_rootfs = config.expected_rootfs_sha256
    if config.rootfs_path is not None:
        if not config.rootfs_path.is_file():
            if expected_rootfs is None:
                return False, "configured rootfs_path is missing or unreadable"
        else:
            try:
                file_rootfs_sha = _sha256_file(config.rootfs_path)
            except RuntimeError as exc:
                return False, f"configured rootfs_path: {exc}"
            if expected_rootfs is not None and not hmac.compare_digest(
                file_rootfs_sha, expected_rootfs
            ):
                return False, "configured rootfs_path digest mismatches expected_rootfs_sha256"
            expected_rootfs = file_rootfs_sha
    if expected_rootfs is None:
        return (
            False,
            "expected rootfs digest unavailable; configure rootfs_path or expected_rootfs_sha256",
        )
    if not hmac.compare_digest(attestation.rootfs_sha256, expected_rootfs):
        return False, "attested rootfs_sha256 mismatch"

    return True, None


def render_openswarm_spec(
    request: ExecutionRequest,
    config: OpenSwarmRunnerConfig | None = None,
) -> str:
    """Render a bridge-only verifier fixture, not a runnable upstream world spec.

    Upstream openswarm-proto forbids unknown fields in [sandbox]. Host-side
    paths (kernel_path, rootfs_path, chroot_base_dir) and network flags stay
    in OpenSwarmRunnerConfig, never inside the [sandbox] TOML table.
    """
    cfg = config or OpenSwarmRunnerConfig()
    return f"""# SwarmLab verifier bridge only. Not an upstream cohort spec.
name = "witness"
[world]
name = "world/world.py:Witness"
seed = 1
duration_s = {request.timeout_seconds}
teams = "1x1"
[agents]
count = 1
client = "nanocodex"
model = "mock"
[sandbox]
kind = "{cfg.sandbox_kind}"
cpus = {cfg.cpus}
memory_mib = {cfg.memory_mib}
[gateway]
mode = "mock"
models = ["mock"]
"""


def build_openswarm_run_argv(
    spec_path: Path,
    *,
    openswarm_bin: str = "openswarm",
    runs_dir: Path | None = None,
    evidence_dir: Path | None = None,
) -> tuple[str, ...]:
    """Build a native upstream ``openswarm run`` CLI argument tuple."""
    if not openswarm_bin.strip():
        raise ValueError("openswarm_bin must be non-empty")
    argv: list[str] = [openswarm_bin, "run"]
    if runs_dir is not None:
        argv.extend(["--runs", str(runs_dir)])
    if evidence_dir is not None:
        argv.extend(["--evidence", str(evidence_dir)])
    argv.extend(["--", str(spec_path)])
    return tuple(argv)


def build_openswarm_replay_argv(
    run_dir: Path,
    *,
    openswarm_bin: str = "openswarm",
) -> tuple[str, ...]:
    """Build a native upstream ``openswarm replay`` CLI argument tuple."""
    if not openswarm_bin.strip():
        raise ValueError("openswarm_bin must be non-empty")
    return (openswarm_bin, "replay", str(run_dir))


def _stderr_tail(text: str) -> str:
    """What the runner said last, so a refusal names its cause."""
    tail = scrub_credentials(text).strip()[-500:]
    return f": {tail}" if tail else ""


def _terminate_group(proc: subprocess.Popen[bytes]) -> None:
    """Ask a running runner to stop, so it can delete its microVM. The caller sends SIGKILL."""
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_TERMINATE_GRACE_SECONDS)


def _run_bounded_subprocess(
    command: tuple[str, ...],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_seconds: float,
    max_output_bytes: int,
    cancel: Callable[[], bool] | None = None,
) -> tuple[int, str, str, bool, float]:
    """Execute a subprocess in its own process group with hard wall-clock and stream caps.

    ``cancel`` is polled while it runs. Once true, the group is stopped and this raises
    ``RuntimeError("STOP")``. A stopped group gets SIGTERM, a short grace, then SIGKILL.
    """
    start = time.monotonic()
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    deadline = start + timeout_seconds
    out_buf, err_buf = bytearray(), bytearray()
    overflow = False
    assert proc.stdout is not None and proc.stderr is not None
    with proc.stdout, proc.stderr, selectors.DefaultSelector() as poller:
        buffers = {proc.stdout.fileno(): out_buf, proc.stderr.fileno(): err_buf}
        for fd in buffers:
            poller.register(fd, selectors.EVENT_READ)
        try:
            while poller.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_seconds)
                if cancel is not None:
                    if cancel():
                        raise RuntimeError("STOP")
                    remaining = min(remaining, _CANCEL_POLL_SECONDS)
                for key, _ in poller.select(remaining):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        poller.unregister(key.fd)
                        continue
                    buf = buffers[key.fd]
                    room = max_output_bytes - len(buf)
                    if len(chunk) > room:
                        overflow = True
                    buf.extend(chunk[:room])
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _terminate_group(proc)
            # Reap any backgrounded descendants in the runner process group on normal exit too.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            if proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2)
    duration = time.monotonic() - start
    returncode = proc.returncode if proc.returncode is not None else 1
    if overflow and returncode == 0:
        returncode = 1
    return (
        returncode,
        out_buf.decode("utf-8", errors="replace"),
        err_buf.decode("utf-8", errors="replace"),
        timed_out,
        duration,
    )


SubprocessExecutor = Callable[
    [tuple[str, ...], Path, Mapping[str, str], float],
    tuple[int, str, str, bool, float],
]


class OpenSwarmJailedRunner:
    """Invoke a jailed Firecracker microVM or OpenSwarm witness with strict attestation."""

    def __init__(
        self,
        config: OpenSwarmRunnerConfig | None = None,
        *,
        executor: SubprocessExecutor | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config or OpenSwarmRunnerConfig()
        self._executor = executor
        self._cancel = cancel

    def _host_kvm_ready(self) -> bool:
        if not os.access("/dev/kvm", os.R_OK | os.W_OK):
            return False
        if not shutil.which(self.config.firecracker_bin, path=HOST_PATH):
            return False
        if not shutil.which(self.config.jailer_bin, path=HOST_PATH):
            return False
        if self.config.kernel_path is not None and not self.config.kernel_path.is_file():
            return False
        return self.config.rootfs_path is None or self.config.rootfs_path.is_file()

    def is_available(self) -> bool:
        """Check whether KVM, Firecracker, jailer, images, and runner binary are ready."""
        if self.config.sandbox_kind != "firecracker":
            return False
        if not self.config.network_disabled:
            return False
        if self.config.require_host_kvm and not self._host_kvm_ready():
            return False

        verifier_cmd = self.config.effective_verifier_command()
        if verifier_cmd is None:
            # Fail closed: upstream openswarm has no 'openswarm witness' subcommand.
            return False
        if self._executor is not None:
            return True
        return shutil.which(verifier_cmd[0], path=HOST_PATH) is not None

    def build_firecracker_vm_config(self) -> dict[str, object]:
        """Build a no-network Firecracker microVM machine configuration dictionary."""
        if self.config.kernel_path is None or self.config.rootfs_path is None:
            raise ValueError("kernel_path and rootfs_path are required for Firecracker config")
        return {
            "boot-source": {
                "kernel_image_path": str(self.config.kernel_path),
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off swarmlab.network=none",
            },
            "drives": [
                {
                    "drive_id": "rootfs",
                    "path_on_host": str(self.config.rootfs_path),
                    "is_root_device": True,
                    "is_read_only": True,
                }
            ],
            "machine-config": {
                "vcpu_count": self.config.cpus,
                "mem_size_mib": self.config.memory_mib,
                "smt": False,
            },
            "network-interfaces": [],
        }

    def build_jailer_command(self, *, vm_id: str, config_path: Path) -> tuple[str, ...]:
        """Build the direct jailer invocation wrapping Firecracker."""
        if not re.fullmatch(r"[A-Za-z0-9-]+", vm_id):
            raise ValueError("invalid vm_id for jailer")
        firecracker_exec, jailer_exec = (
            shutil.which(name, path=HOST_PATH) or name
            for name in (self.config.firecracker_bin, self.config.jailer_bin)
        )
        return (
            jailer_exec,
            "--id",
            vm_id,
            "--exec-file",
            firecracker_exec,
            "--uid",
            str(self.config.jailer_uid),
            "--gid",
            str(self.config.jailer_gid),
            "--chroot-base-dir",
            str(self.config.chroot_base_dir),
            "--new-pid-ns",
            "--",
            "--no-api",
            "--config-file",
            str(config_path),
        )

    def build_runner_command(
        self,
        *,
        spec_path: Path,
        guest_env_path: Path,
        request: ExecutionRequest,
        vm_id: str,
    ) -> tuple[str, ...]:
        """Build the witness runner invocation with explicit isolation bounds."""
        base = self.config.effective_verifier_command()
        if base is None:
            raise ValueError(
                "verifier_command must be configured for SwarmLab verification; "
                "upstream openswarm does not provide an openswarm witness subcommand"
            )
        args: list[str] = [
            *base,
            "--spec",
            str(spec_path),
            "--workdir",
            str(request.workdir.resolve()),
            "--env-file",
            str(guest_env_path),
            "--network=none",
            "--firecracker-bin",
            self.config.firecracker_bin,
            "--jailer-bin",
            self.config.jailer_bin,
            "--chroot-base-dir",
            str(self.config.chroot_base_dir),
            "--cpus",
            str(self.config.cpus),
            "--memory-mib",
            str(self.config.memory_mib),
            "--timeout-seconds",
            str(request.timeout_seconds),
            "--vm-id",
            vm_id,
            "--json-attestation",
        ]
        if self.config.kernel_path is not None:
            args.extend(["--kernel", str(self.config.kernel_path)])
        if self.config.rootfs_path is not None:
            args.extend(["--rootfs", str(self.config.rootfs_path)])
        args.append("--")
        args.extend(request.command)
        return tuple(args)

    def __call__(self, spec: str, request: ExecutionRequest) -> ExecutionOutput:
        """Execute request inside a jailed Firecracker witness and verify attestation."""
        guest_env = build_guest_env(request, self.config)
        command_digest = compute_command_digest(request.command)
        env_digest = compute_env_digest(guest_env)
        vm_id = f"swarmlab-{uuid.uuid4().hex[:16]}"

        if self.config.sandbox_kind != "firecracker":
            return self._downgraded_output(
                reason=f"sandbox_kind={self.config.sandbox_kind!r} cannot claim Firecracker acceptance",
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=1,
                stdout="",
                stderr="non-firecracker sandbox_kind rejected by jailed runner",
                duration_seconds=0.0,
                timed_out=False,
            )

        if not self.config.network_disabled or not request.network_disabled:
            return self._downgraded_output(
                reason="network isolation disabled; cannot grant Firecracker acceptance",
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=1,
                stdout="",
                stderr="network isolation disabled",
                duration_seconds=0.0,
                timed_out=False,
            )

        if not self.config.require_host_kvm:
            return self._downgraded_output(
                reason="host KVM admission disabled (require_host_kvm=False); cannot grant Firecracker acceptance",
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=1,
                stdout="",
                stderr="host KVM admission disabled",
                duration_seconds=0.0,
                timed_out=False,
            )

        if self.config.effective_verifier_command() is None:
            return self._downgraded_output(
                reason="verifier_command is not configured; upstream openswarm has no witness subcommand",
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=1,
                stdout="",
                stderr="verifier_command unconfigured",
                duration_seconds=0.0,
                timed_out=False,
            )

        if self._executor is None and not self._host_kvm_ready():
            return self._downgraded_output(
                reason="host KVM, Firecracker, jailer, or image paths unavailable",
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=1,
                stdout="",
                stderr="host KVM or image admission failed",
                duration_seconds=0.0,
                timed_out=False,
            )

        with tempfile.TemporaryDirectory(prefix="swarmlab-openswarm-") as tmpdir:
            tmp_path = Path(tmpdir)
            spec_path = tmp_path / "witness.toml"
            guest_env_path = tmp_path / "guest-env.json"
            spec_path.write_text(spec, encoding="utf-8")
            guest_env_path.write_text(
                json.dumps(guest_env, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            os.chmod(spec_path, 0o600)
            os.chmod(guest_env_path, 0o600)

            cmd = self.build_runner_command(
                spec_path=spec_path,
                guest_env_path=guest_env_path,
                request=request,
                vm_id=vm_id,
            )
            # Host runner process receives a clean minimal environment with zero provider secrets.
            runner_env = {
                "PATH": HOST_PATH,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
                "SWARMLAB_VM_ID": vm_id,
                "SWARMLAB_COMMAND_DIGEST": command_digest,
                "SWARMLAB_ENV_DIGEST": env_digest,
                "SWARMLAB_GUEST_TOKEN": guest_env["SWARMLAB_GUEST_TOKEN"],
            }
            hard_timeout = float(request.timeout_seconds) + self.config.host_overhead_seconds
            if self._executor is not None:
                rc, raw_out, raw_err, timed_out, duration = self._executor(
                    cmd, request.workdir, runner_env, hard_timeout
                )
            else:
                rc, raw_out, raw_err, timed_out, duration = _run_bounded_subprocess(
                    cmd,
                    cwd=request.workdir,
                    env=runner_env,
                    timeout_seconds=hard_timeout,
                    max_output_bytes=self.config.max_output_bytes,
                    cancel=self._cancel,
                )

        if timed_out:
            return self._downgraded_output(
                reason="runner timed out before emitting microVM attestation"
                + _stderr_tail(raw_err),
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=124,
                stdout="",
                stderr=scrub_credentials(raw_err),
                duration_seconds=duration,
                timed_out=True,
            )

        try:
            attestation = MicroVMAttestation.from_json(raw_out)
        except (ValueError, json.JSONDecodeError) as exc:
            return self._downgraded_output(
                reason=f"missing or malformed microVM attestation ({exc})" + _stderr_tail(raw_err),
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=rc if rc != 0 else 1,
                stdout=scrub_credentials(raw_out),
                stderr=scrub_credentials(raw_err),
                duration_seconds=duration,
                timed_out=False,
            )

        valid, rejection = verify_microvm_attestation(
            attestation,
            request=request,
            config=self.config,
            expected_command_digest=command_digest,
            expected_env_digest=env_digest,
            expected_vm_id=vm_id,
        )
        scrubbed_stdout = scrub_credentials(attestation.stdout)
        scrubbed_stderr = scrub_credentials(attestation.stderr or raw_err)

        if not valid:
            return self._downgraded_output(
                reason=f"attestation rejected: {rejection}",
                command_digest=command_digest,
                env_digest=env_digest,
                returncode=attestation.returncode if attestation.returncode != 0 else 1,
                stdout=scrubbed_stdout,
                stderr=scrubbed_stderr,
                duration_seconds=attestation.duration_seconds or duration,
                timed_out=attestation.timed_out,
            )

        identity = f"firecracker:{attestation.vm_id}:{attestation.kernel_sha256}:{attestation.rootfs_sha256}"
        digest = compute_environment_digest(
            SandboxKind.OPENSWARM_FIRECRACKER,
            identity,
            command_digest,
            env_digest,
        )
        return ExecutionOutput(
            returncode=attestation.returncode,
            stdout=scrubbed_stdout,
            stderr=scrubbed_stderr,
            duration_seconds=attestation.duration_seconds or duration,
            timed_out=attestation.timed_out,
            sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
            security_acceptance=True,
            allow_unsandboxed_reason=None,
            environment_digest=digest,
        )

    def _downgraded_output(
        self,
        *,
        reason: str,
        command_digest: str,
        env_digest: str,
        returncode: int,
        stdout: str,
        stderr: str,
        duration_seconds: float,
        timed_out: bool,
    ) -> ExecutionOutput:
        digest = compute_environment_digest(
            SandboxKind.LOCAL_PROCESS,
            f"downgraded:{reason}",
            command_digest,
            env_digest,
        )
        return ExecutionOutput(
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration_seconds,
            timed_out=timed_out,
            sandbox_kind=SandboxKind.LOCAL_PROCESS,
            security_acceptance=False,
            allow_unsandboxed_reason=reason,
            environment_digest=digest,
        )


class OpenSwarmBackend:
    """Layer 1A Firecracker microVM execution backend with fail-closed attestation."""

    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER
    security_acceptance: bool = True

    def __init__(
        self,
        jailed_runner: Callable[[str, ExecutionRequest], ExecutionOutput] | None = None,
        *,
        config: OpenSwarmRunnerConfig | None = None,
        fallback_backend: ExecutionBackend | None = None,
    ) -> None:
        self.config = config or (
            jailed_runner.config
            if isinstance(jailed_runner, OpenSwarmJailedRunner)
            else OpenSwarmRunnerConfig()
        )
        self._runner = jailed_runner
        self._fallback_backend = fallback_backend

    def is_available(self) -> bool:
        if self._runner is None:
            return False
        if isinstance(self._runner, OpenSwarmJailedRunner):
            return self._runner.is_available()
        binary = shutil.which(self.config.openswarm_bin, path=HOST_PATH)
        if (
            not binary
            or not os.access("/dev/kvm", os.R_OK | os.W_OK)
            or not all(
                shutil.which(name, path=HOST_PATH)
                for name in (self.config.firecracker_bin, self.config.jailer_bin)
            )
        ):
            return False
        # The upstream doctor exits nonzero when host admission checks fail.
        try:
            result = subprocess.run(
                (binary, "doctor"),
                cwd="/",
                env={"PATH": HOST_PATH},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def _run_fallback(self, request: ExecutionRequest, reason: str) -> ExecutionOutput:
        if self._fallback_backend is None:
            raise RuntimeError(reason)
        fallback_output = self._fallback_backend.run(request)
        if (
            fallback_output.security_acceptance
            or fallback_output.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        ):
            raise RuntimeError("fallback backend cannot claim Firecracker security acceptance")
        fallback_reason = fallback_output.allow_unsandboxed_reason
        if fallback_output.sandbox_kind is SandboxKind.LOCAL_PROCESS and not (
            fallback_reason and fallback_reason.strip()
        ):
            fallback_reason = f"fallback from openswarm: {reason}"
        return ExecutionOutput(
            returncode=fallback_output.returncode,
            stdout=scrub_credentials(fallback_output.stdout),
            stderr=scrub_credentials(fallback_output.stderr),
            duration_seconds=fallback_output.duration_seconds,
            timed_out=fallback_output.timed_out,
            sandbox_kind=fallback_output.sandbox_kind,
            security_acceptance=False,
            allow_unsandboxed_reason=fallback_reason,
            environment_digest=fallback_output.environment_digest,
            truncated=fallback_output.truncated,
        )

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        if not self.is_available() or self._runner is None:
            return self._run_fallback(request, "OpenSwarm jailed witness deployment unavailable")
        spec = render_openswarm_spec(request, self.config)
        output = self._runner(spec, request)
        if (
            output.sandbox_kind != SandboxKind.OPENSWARM_FIRECRACKER
            or not output.security_acceptance
        ):
            if self._fallback_backend is not None:
                return self._run_fallback(
                    request,
                    output.allow_unsandboxed_reason
                    or "runner did not return attested Firecracker confinement",
                )
            raise RuntimeError(
                output.allow_unsandboxed_reason or "runner did not accept Firecracker confinement"
            )
        return output
