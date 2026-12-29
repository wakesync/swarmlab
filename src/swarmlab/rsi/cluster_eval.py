"""Run pack verifications for the outer harness RSI loop inside Firecracker worker VMs.

Every grade gets its own cold-booted VM on a worker daemon, so model-written code never
runs on the coordinator and one candidate cannot affect the next. There is no local
fallback: when no worker qualifies, :class:`ClusterError` is raised.

A node qualifies only while ``/v1/health`` reports ``ok``, ``cpu_firecracker`` hardware
and an explicit ``witness_only: false``. This is checked again before every VM.

:class:`ClusterError` means "not measured". It must reach the loop as an episode error,
never as a wrong answer, so that an incumbent outage cannot count as a candidate win.
Messages name a node and a status, never a task, a source or a token.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import ipaddress
import json
import math
import random
import re
import shlex
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from http.client import HTTPException
from statistics import median
from typing import Any, Final, cast
from urllib.parse import urlsplit

from swarmlab.rsi import _bounded

__all__ = [
    "ClusterError",
    "CpuVerdict",
    "EvaluationStopping",
    "FirecrackerEvaluator",
    "NodeHealth",
    "NodeIneligible",
    "WorkerBusy",
    "WorkerClient",
    "WorkerFault",
    "check_worker_url",
    "parse_cpu_verdict",
    "parse_ticket_outputs",
]

REQUIRED_HARDWARE: Final = "cpu_firecracker"
TOKEN_HEADER: Final = "X-Swarmlab-Worker-Token"
MIN_TOKEN_BYTES: Final = 32
MAX_SOURCE_BYTES: Final = 1 << 20
_MAX_RESPONSE_BYTES: Final = 16 * 1024 * 1024
# The guest agent accepts one JSON request of at most 64 KiB.
_CHUNK: Final = 32_768
_JOB_PATH: Final = "/tmp/harness-rsi-job"
_NODE_COOLDOWN_S: Final = 30.0
_CASE_TIMEOUT_S: Final = 5
_CPU_TIMEOUT_S: Final = 60
_SESSION_PATH: Final = re.compile(r"[0-9a-f]{32}")

# Runs inside the guest as uid 1000. It uses the unmodified pack files from the job.
# Ticket jobs carry inputs only. Expected values stay on the coordinator.
GUEST_DRIVER: Final = r"""
import base64, dataclasses, hashlib, hmac, json, os, secrets, socket, subprocess, sys, tempfile, zlib
from pathlib import Path

if sys.version_info < (3, 12):
    sys.exit(78)
if len(sys.argv) == 1:
    import ctypes, resource, sqlite3
    print("ready")
    sys.exit(0)
import stat, math

def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj

def finite(token):
    n = float(token)
    if not math.isfinite(n):
        raise ValueError("nonfinite")
    return n

def decode(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)

fd = os.open(sys.argv[1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
try:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_size > 32 << 20:
        sys.exit(79)
    with os.fdopen(fd, "rb", closefd=False) as stream:
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size:
        sys.exit(79)
finally:
    os.close(fd)
packed = base64.b64decode(data, validate=True)
if hashlib.sha256(packed).hexdigest() != sys.argv[2]:
    sys.exit(79)
os.unlink(sys.argv[1])
decoder = zlib.decompressobj()
raw = decoder.decompress(packed, (16 << 20) + 1)
if len(raw) > 16 << 20 or not decoder.eof or decoder.unused_data:
    sys.exit(79)
job = decode(raw)
root = Path(tempfile.mkdtemp())
for name, text in job["files"].items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())


def answer(inputs):
    reader, writer = socket.socketpair()
    with reader, writer, tempfile.TemporaryDirectory() as empty:
        os.chmod(empty, 0o500)
        nonce = secrets.token_hex(16)
        fd = writer.fileno()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", job["child"], job["task_id"], str(fd)],
                cwd=empty,
                env={},
                pass_fds=(fd,),
                input=json.dumps([job["source"], inputs, nonce]).encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=job["case_timeout_s"],
            )
        except subprocess.TimeoutExpired:
            return None
        writer.close()
        if proc.returncode != 0:
            return None
        reader.settimeout(1)
        with reader.makefile("rb") as stream:
            payload = stream.read(4097)
    if not payload or len(payload) > 4096:
        return None
    try:
        envelope = decode(payload)
    except (ValueError, RecursionError):
        return None
    if not isinstance(envelope, dict) or set(envelope) != {"nonce", "value"}:
        return None
    got = envelope["nonce"]
    if not isinstance(got, str) or not hmac.compare_digest(got.encode(), nonce.encode()):
        return None
    return {"value": envelope["value"]}


if job["kind"] == "cpu":
    sys.path.insert(0, str(root / "src/swarmlab/adapters"))
    import cpu_perf_regression as pack

    task = pack.materialize_task(
        job["task_id"], root / "task", allow_held_out=job["allow_held_out"]
    )
    result = pack.verify_candidate(
        task, job["source"], reps=job["reps"], paired=True, expected_task_id=job["task_id"]
    )
    print(json.dumps(dataclasses.asdict(result)))
else:
    outputs = []
    for index, inputs in enumerate(job["inputs"]):
        outputs.append(answer(inputs))
        # The visible cases feed the next turn, so run all of them. One hidden miss decides.
        if outputs[-1] is None and index >= job["visible"]:
            break
    print(json.dumps(outputs))
"""


class ClusterError(RuntimeError):
    """The verification was not measured. Never treat this as a wrong answer."""


class EvaluationStopping(ClusterError):
    """The coordinator requested shutdown."""


class WorkerFault(ClusterError):
    """A transport or worker failure. A fresh VM may succeed."""


class WorkerBusy(ClusterError):
    """The worker has no free slot. Nothing ran."""


class NodeIneligible(ClusterError):
    """The node must not run candidate code."""


# ---------------------------------------------------------------------------
# Worker client
# ---------------------------------------------------------------------------


def check_worker_url(url: str) -> str:
    """Return a clean worker origin. Plain HTTP is allowed only to private addresses."""
    parts = urlsplit(url.strip())
    host = parts.hostname or ""
    try:
        address = ipaddress.ip_address(host)
        private = address.is_loopback or any(
            address in ipaddress.ip_network(net)
            for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")
        )
    except ValueError:
        private = host == "localhost"
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("a worker URL must be http:// or https://")
    if parts.scheme == "http" and not private:
        raise ValueError("a worker URL over plain http needs a private IP address")
    if parts.username is not None or parts.password is not None:
        raise ValueError("a worker URL must not contain credentials")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError("a worker URL must not contain a path or query")
    netloc = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{netloc}" + (f":{parts.port}" if parts.port else "")


@dataclass(frozen=True)
class NodeHealth:
    node: str
    daemon_id: str
    # A thin-pool worker accepts an empty session only at the size of its base disk.
    work_mib: int


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class WorkerClient:
    """Bounded client for one worker daemon. It never retries and never logs the token."""

    def __init__(self, url: str, token: str, *, timeout_s: float = 15.0) -> None:
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("worker timeout must be positive and finite")
        if len(token.encode()) < MIN_TOKEN_BYTES or not re.fullmatch(r"[!-~]+", token):
            raise ValueError(f"the worker token must be at least {MIN_TOKEN_BYTES} ASCII bytes")
        self.url = check_worker_url(url)
        self._token, self._timeout_s = token, timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def __repr__(self) -> str:
        return f"WorkerClient({self.url!r})"

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, object]:
        request = urllib.request.Request(
            self.url + path,
            data=None if method == "GET" else json.dumps(payload or {}).encode(),
            headers={"Content-Type": "application/json", TOKEN_HEADER: self._token},
            method=method,
        )
        try:
            with self._opener.open(request, timeout=timeout_s or self._timeout_s) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            # The reply body may echo guest details, so report only the status.
            exc.close()
            if path in ("/v1/health", "/v1/sessions") and exc.code in (400, 401, 403):
                raise NodeIneligible(f"worker refused {path} with HTTP {exc.code}") from None
            if exc.code == 429:
                raise WorkerBusy("worker is at capacity") from None
            if exc.code in (408, 409) or exc.code >= 500:
                raise WorkerFault(f"worker returned HTTP {exc.code}") from None
            raise ClusterError(f"worker refused the request with HTTP {exc.code}") from None
        except (OSError, HTTPException) as exc:
            raise WorkerFault(f"worker unreachable: {type(exc).__name__}") from None
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise WorkerFault("worker reply is too large")
        try:
            parsed: object = _bounded.loads(raw)
        except (ValueError, RecursionError):
            parsed = None
        if not isinstance(parsed, dict):
            raise WorkerFault("worker sent a malformed reply")
        return cast(dict[str, object], parsed)

    def eligible_health(self) -> NodeHealth:
        """Return the node's health, or raise unless it may run candidate code."""
        obj = self._request("GET", "/v1/health")
        # An absent flag is not a "no": refuse any node that does not state its role.
        if obj.get("witness_only") is not False or obj.get("exclusive_verify") is not False:
            raise NodeIneligible("node is reserved for the Witness or does not state its role")
        if obj.get("hardware") != REQUIRED_HARDWARE:
            raise NodeIneligible(f"node does not report {REQUIRED_HARDWARE} hardware")
        if obj.get("ok") is not True:
            raise WorkerFault("node does not report ok")
        if obj.get("draining", False) is not False:
            raise WorkerFault("node is draining")
        node, daemon_id = obj.get("node"), obj.get("daemon_id")
        if not isinstance(node, str) or not isinstance(daemon_id, str) or not daemon_id:
            raise WorkerFault("node health is malformed")
        work = obj.get("thin_pool_work_mib")
        return NodeHealth(node[:128], daemon_id, work if type(work) is int else 512)

    def create_session(self, *, vcpus: int, mem_mib: int, work_mib: int) -> tuple[str, object]:
        """Cold-boot a VM without repository, network or gateway. Returns (id, daemon_id)."""
        obj = self._request(
            "POST",
            "/v1/sessions",
            {
                "vcpus": vcpus,
                "mem_mib": mem_mib,
                "work_mib": work_mib,
                "use_snapshot": False,
                "bridge_gateway": False,
            },
            timeout_s=self._timeout_s + 180,
        )
        session_id = obj.get("session_id")
        if not isinstance(session_id, str) or not _SESSION_PATH.fullmatch(session_id):
            raise WorkerFault("worker sent a malformed session")
        return session_id, obj.get("daemon_id")

    def exec(self, session_id: str, cmd: str, *, timeout_s: int) -> tuple[int, str]:
        if type(timeout_s) is not int or not 1 <= timeout_s <= 1800:
            raise ValueError("command timeout must be an integer in [1, 1800]")
        obj = self._request(
            "POST",
            f"/v1/sessions/{session_id}/exec",
            {"cmd": cmd, "timeout_s": timeout_s},
            timeout_s=timeout_s + 30,
        )
        code, stdout = obj.get("exit_code"), obj.get("stdout")
        if obj.get("timed_out", False) is not False or obj.get("error") is not None:
            raise WorkerFault("worker reported command failure")
        if type(code) is not int or not isinstance(stdout, str):
            raise WorkerFault("worker sent a malformed command result")
        return code, stdout

    def delete_session(self, session_id: str) -> None:
        self._request("DELETE", f"/v1/sessions/{session_id}", timeout_s=self._timeout_s + 75)


# ---------------------------------------------------------------------------
# Guest replies
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CpuVerdict:
    """Validated ``cpu_perf_regression.Result`` without the raw timings."""

    passed: bool
    public_passed: bool
    speedup: float | None
    improved: bool
    error: str


def _loads(stdout: str) -> object:
    try:
        if len(stdout) > _MAX_RESPONSE_BYTES:
            raise ValueError("oversized result")
        return _bounded.loads(stdout)
    except (ValueError, RecursionError):
        raise WorkerFault("guest sent a malformed result") from None


def parse_cpu_verdict(stdout: str, reps: int) -> CpuVerdict:
    """Check the guest's report and recompute its speedup from the raw timings.

    These are the consistency rules of ``cpu_perf_regression.verify_candidate``,
    applied again because the report crossed a trust boundary.
    """
    if type(reps) is not int or not 1 <= reps <= 10000:
        raise WorkerFault("invalid repetition count")
    raw = _loads(stdout)
    bad = WorkerFault("guest sent an inconsistent benchmark report")
    fields = {
        "verdict",
        "infra_error",
        "public_passed",
        "hidden_passed",
        "speedup",
        "improved",
        "abba_ns",
        "error",
    }
    if not isinstance(raw, dict) or cast(dict[str, object], raw).keys() != fields:
        raise bad
    data = cast(dict[str, Any], raw)
    public, hidden, improved = data["public_passed"], data["hidden_passed"], data["improved"]
    speedup, rows, error = data["speedup"], data["abba_ns"], data["error"]
    if (
        data["infra_error"] is not None
        or any(type(flag) is not bool for flag in (public, hidden, improved))
        or not isinstance(error, str)
        or not isinstance(rows, list)
        or (hidden and not public)
    ):
        raise bad
    rows = cast(list[Any], rows)
    if data["verdict"] == "fail":
        if rows or speedup is not None or improved:
            raise bad
        return CpuVerdict(False, public, None, False, error[:200])
    if data["verdict"] != "pass" or not hidden or error or len(rows) != reps:
        raise bad
    ratios: list[float] = []
    for row in rows:
        if not isinstance(row, list) or len(cast(list[Any], row)) != 4:
            raise bad
        a, b, c, d = cast(list[Any], row)
        if (
            any(type(x) is not int or not 0 < x < 2**63 for x in (a, b, c, d))
            or min(a, d) < 100_000
        ):
            raise bad
        ratios.append((a + d) / (b + c))
    ratios.sort()
    if type(speedup) is not float or not math.isfinite(speedup) or speedup != median(ratios):
        raise bad
    if improved and (speedup < 1.15 or ratios[(reps - 1) // 4] <= 1.05):
        raise bad
    return CpuVerdict(True, True, speedup, improved, "")


def parse_ticket_outputs(stdout: str, cases: int, visible: int) -> list[tuple[object] | None]:
    """Return one entry per case: a 1-tuple with the value, or None for no valid answer."""
    if type(cases) is not int or type(visible) is not int or not 0 <= visible <= cases <= 50000:
        raise WorkerFault("invalid case count")
    raw = _loads(stdout)
    bad = WorkerFault("guest sent an inconsistent ticket report")
    if not isinstance(raw, list) or len(cast(list[object], raw)) > cases:
        raise bad
    out: list[tuple[object] | None] = []
    for item in cast(list[object], raw):
        if item is None:
            out.append(None)
        elif isinstance(item, dict) and cast(dict[str, object], item).keys() == {"value"}:
            out.append((cast(dict[str, object], item)["value"],))
        else:
            raise bad
    # The driver may stop early only on a hidden case without an answer.
    if len(out) != cases and not (visible < len(out) < cases and out[-1] is None):
        raise bad
    return out + [None] * (cases - len(out))


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


class _Node:
    def __init__(self, client: WorkerClient) -> None:
        self.client = client
        self.active = 0
        self.down_until = 0.0
        self.name = client.url
        self.daemon_id = ""
        self.excluded = ""


def _pack_job(job: Mapping[str, object]) -> bytes:
    raw = json.dumps(job, allow_nan=False).encode()
    if len(raw) > 16 << 20:
        raise ClusterError("job exceeds size limit")
    packed = zlib.compress(raw)
    if len(packed) > 16 << 20:
        raise ClusterError("compressed job exceeds size limit")
    return packed


class FirecrackerEvaluator:
    """Spread verifications over the eligible nodes, one fresh VM each.

    At most ``per_node`` VMs run on a node. A failed VM is replaced by a new one, on
    another node when possible, up to ``attempts`` times. A full cluster is waited for,
    up to ``busy_wait_s``, because nothing ran there.
    """

    def __init__(
        self,
        clients: Sequence[WorkerClient],
        *,
        per_node: int = 2,
        attempts: int = 4,
        busy_wait_s: float = 900.0,
        vcpus: int = 2,
        mem_mib: int = 2048,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if type(busy_wait_s) not in (int, float) or not 0 <= busy_wait_s <= 86400:
            raise ValueError("capacity wait must be finite and nonnegative")
        if not 1 <= len(clients) <= 4096 or any(
            type(n) is not int or not 1 <= n <= cap
            for n, cap in ((per_node, 4096), (attempts, 1024), (vcpus, 1024), (mem_mib, 1 << 24))
        ):
            raise ValueError("invalid cluster size, resource or attempt limit")
        if len({client.url for client in clients}) != len(clients):
            raise ValueError("worker URLs must be unique")
        self._nodes = [_Node(client) for client in clients]
        self._per_node, self._attempts = per_node, attempts
        self._busy_wait_s, self._sleep = busy_wait_s, sleep
        self._vcpus, self._mem_mib = vcpus, mem_mib
        self._ready = threading.Condition()
        self._last_exclusion = ""
        self._retries = self._undeleted = self._vms = 0
        # The loop sets this, so that an interrupt also ends the waits here.
        self.stopping: Callable[[], bool] = lambda: False

    # -- nodes ---------------------------------------------------------------

    def status(self) -> dict[str, object]:
        with self._ready:
            return {
                "isolation": REQUIRED_HARDWARE,
                "nodes": [n.name for n in self._nodes if not n.excluded],
                "excluded_nodes": {n.name: n.excluded for n in self._nodes if n.excluded},
                "vms": self._vms,
                "vm_retries": self._retries,
                "vms_left_to_idle_reaper": self._undeleted,
            }

    def _check(self, node: _Node) -> NodeHealth:
        """Check the node now. An ineligible node is excluded for the rest of the run."""
        try:
            health = node.client.eligible_health()
            with self._ready:
                if any(
                    n is not node and not n.excluded and n.daemon_id == health.daemon_id
                    for n in self._nodes
                ):
                    raise NodeIneligible("another URL already reaches this worker daemon")
                node.name, node.daemon_id = health.node, health.daemon_id
            return health
        except NodeIneligible as exc:
            self._exclude(node, str(exc))
            raise

    def _exclude(self, node: _Node, reason: str) -> None:
        with self._ready:
            node.excluded = reason
            self._last_exclusion = reason
            self._ready.notify_all()

    def check_nodes(self, *, probe_guest: bool = False) -> None:
        """Raise :class:`ClusterError` unless at least one node can run candidate code.

        ``probe_guest`` also boots a VM on each node and checks for Python 3.12, so a
        node with another guest image is excluded before any model call is paid for.
        """
        usable = 0
        problems: list[str] = []
        for node in self._nodes:
            if node.excluded:
                problems.append(node.excluded)
                continue
            try:
                health = self._check(node)
                if probe_guest:
                    self._probe(node, health)
                usable += 1
            except ClusterError as exc:
                problems.append(str(exc))
        if not usable:
            raise ClusterError("no eligible Firecracker node: " + "; ".join(sorted(set(problems))))

    def _probe(self, node: _Node, health: NodeHealth) -> None:
        with self._vm(node, health) as session_id:
            code, stdout = node.client.exec(session_id, self._driver(), timeout_s=30)
        if code != 0 or stdout != "ready\n":
            reason = "guest image has no Python 3.12 or lacks ticket dependencies"
            self._exclude(node, reason)
            raise NodeIneligible(reason)

    def _pick(self, avoid: _Node | None) -> _Node:
        with self._ready:
            while True:
                if self.stopping():
                    raise EvaluationStopping("evaluation is stopping")
                usable = [n for n in self._nodes if not n.excluded]
                if not usable:
                    raise ClusterError(
                        f"no eligible Firecracker node is left: {self._last_exclusion}"
                    )
                free = [n for n in usable if n.active < self._per_node]
                if free:
                    now = time.monotonic()
                    node = min(free, key=lambda n: (n.down_until > now, n is avoid, n.active))
                    node.active += 1
                    return node
                self._ready.wait(1.0)

    def _release(self, node: _Node) -> None:
        with self._ready:
            node.active -= 1
            self._ready.notify()

    # -- one VM --------------------------------------------------------------

    @staticmethod
    def _driver(*args: str) -> str:
        return shlex.join(["python3", "-I", "-B", "-S", "-c", GUEST_DRIVER, *args])

    @contextlib.contextmanager
    def _vm(self, node: _Node, health: NodeHealth) -> Generator[str]:
        try:
            session_id, daemon_id = node.client.create_session(
                vcpus=self._vcpus, mem_mib=self._mem_mib, work_mib=health.work_mib
            )
        except NodeIneligible as exc:
            self._exclude(node, str(exc))
            raise
        with self._ready:
            self._vms += 1
        try:
            if daemon_id != health.daemon_id:
                raise WorkerFault("the worker daemon changed after its health check")
            yield session_id
        finally:
            self._delete(node, session_id)

    def _delete(self, node: _Node, session_id: str) -> None:
        for attempt in range(3):
            if attempt:
                self._sleep(0.5 * attempt)
            try:
                node.client.delete_session(session_id)
                return
            except (WorkerFault, WorkerBusy):
                continue
            except ClusterError:
                return  # The daemon no longer knows the session.
        # The result stays valid. The daemon removes idle sessions itself.
        with self._ready:
            self._undeleted += 1

    def _attempt[T](self, node: _Node, job: bytes, timeout_s: int, parse: Callable[[str], T]) -> T:
        health = self._check(node)
        data = base64.b64encode(job).decode("ascii")
        with self._vm(node, health) as session_id:
            for offset in range(0, len(data), _CHUNK):
                chunk = data[offset : offset + _CHUNK]
                code, _ = node.client.exec(
                    session_id, f"printf %s {chunk} >> {_JOB_PATH}", timeout_s=30
                )
                if code != 0:
                    raise WorkerFault("guest upload failed")
            command = self._driver(_JOB_PATH, hashlib.sha256(job).hexdigest())
            code, stdout = node.client.exec(session_id, command, timeout_s=timeout_s)
            if code != 0:
                raise WorkerFault(f"guest driver exited with {code}")
            return parse(stdout)

    def _run[T](
        self,
        job: Mapping[str, object],
        timeout_s: int,
        parse: Callable[[str], T],
        validate: Callable[[_Node, T], None] | None = None,
    ) -> T:
        packed = _pack_job(job)
        busy_until = time.monotonic() + self._busy_wait_s
        failures = waits = 0
        avoid: _Node | None = None
        while True:
            node = self._pick(avoid)
            try:
                result = self._attempt(node, packed, timeout_s, parse)
                if validate is not None:
                    validate(node, result)
                return result
            except NodeIneligible:
                continue  # Excluded now. _pick raises once no node is left.
            except WorkerBusy:
                if time.monotonic() >= busy_until:
                    raise
                waits += 1
            except WorkerFault as exc:
                failures += 1
                with self._ready:
                    self._retries += failures < self._attempts
                    node.down_until = time.monotonic() + _NODE_COOLDOWN_S
                if failures >= self._attempts:
                    raise ClusterError(f"gave up after {failures} VMs: {exc}") from None
            finally:
                self._release(node)
            avoid = node
            self._sleep(min(15.0, 1.5 ** min(failures + waits, 8)) * random.uniform(0.5, 1.0))

    # -- packs ---------------------------------------------------------------

    def run_cpu(
        self,
        files: Mapping[str, str],
        task_id: str,
        source: str,
        *,
        reps: int,
        allow_held_out: bool = False,
    ) -> CpuVerdict:
        """Run ``verify_candidate`` in a VM. ``files`` holds the adapter and its pack files."""
        if type(reps) is not int or not 1 <= reps <= 10000 or len(files) > 4096:
            raise ValueError("invalid CPU job bounds")
        job = {
            "kind": "cpu",
            "files": dict(files),
            "task_id": task_id,
            "source": source,
            "reps": reps,
            "allow_held_out": allow_held_out,
        }
        return self._run(job, _CPU_TIMEOUT_S, lambda out: parse_cpu_verdict(out, reps))

    def run_ticket(
        self,
        child: str,
        task_id: str,
        source: str,
        inputs: Sequence[object],
        *,
        visible: int,
        baseline: str,
        public: int,
        matches: Callable[[int, tuple[object] | None], bool],
    ) -> list[tuple[object] | None]:
        """Collect the candidate's answers. The first ``visible`` inputs always all run."""
        if (
            type(visible) is not int
            or type(public) is not int
            or not 0 <= public <= len(inputs) <= 50000
            or not 0 <= visible <= len(inputs)
        ):
            raise ValueError("invalid ticket case counts")
        job = {
            "kind": "ticket",
            "files": dict[str, str](),
            "child": child,
            "task_id": task_id,
            "source": source,
            "inputs": list(inputs),
            "visible": visible,
            "case_timeout_s": _CASE_TIMEOUT_S,
        }

        def validate(node: _Node, outputs: list[tuple[object] | None]) -> None:
            if all(matches(i, output) for i, output in enumerate(outputs)):
                return
            # A fresh VM on the same worker distinguishes a broken image from a wrong answer.
            reference = dict(job, source=baseline, inputs=list(inputs[:public]), visible=public)
            answers = self._attempt(
                node,
                _pack_job(reference),
                timeout_s,
                lambda out: parse_ticket_outputs(out, public, public),
            )
            if not all(matches(i, output) for i, output in enumerate(answers)):
                raise WorkerFault("the pinned baseline fails its public cases")

        timeout_s = min(1800, 30 + (_CASE_TIMEOUT_S + 1) * len(inputs))
        return self._run(
            job, timeout_s, lambda out: parse_ticket_outputs(out, len(inputs), visible), validate
        )
