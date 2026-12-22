"""Tiny synthetic guest: no network, Rust toolchain, VM or proof corpus needed."""

import contextlib
import errno
import fcntl
import hashlib
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts.fp2 import FP2_FAST, FP2_INDEX, fp2_bound
from swarmlab.harness.live_agent import AgentLimits, LiveMicroVMAgent, RemoteWorkerClient
from swarmlab.harness.referee import parse_reference_bench_output
from swarmlab.harness.reference_bench import (
    bench_command,
    bench_guidance,
    default_reps,
    requests_full_bench,
)
from test_two_stage_witness import ScriptedChatClient, StubWorker, _tool_turn

_FLASHPROVE_VERIFIER = (
    (
        Path(os.environ["SWARMLAB_FLASHPROVE_DIR"])
        if "SWARMLAB_FLASHPROVE_DIR" in os.environ
        else Path.home() / "projects" / "flashprove"
    )
    / "scripts"
    / "bench_fp2_verifier.py"
)


def _probe_pid_namespace() -> str | None:
    """Return None if this host supports creating a PID namespace, else a skip reason."""
    if sys.platform != "linux":
        return f"Linux PID namespaces unavailable on {sys.platform}"
    probe = (
        "import ctypes, os, sys\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "unshare = libc.unshare\n"
        "unshare.argtypes = [ctypes.c_int]\n"
        "unshare.restype = ctypes.c_int\n"
        "CLONE_NEWUSER, CLONE_NEWPID = 0x10000000, 0x20000000\n"
        "flags = CLONE_NEWPID if os.getuid() == 0 else (CLONE_NEWUSER | CLONE_NEWPID)\n"
        "if unshare(flags) != 0:\n"
        "    err = ctypes.get_errno()\n"
        "    if os.getuid() == 0 and unshare(CLONE_NEWUSER | CLONE_NEWPID) == 0:\n"
        "        err = 0\n"
        "    if err:\n"
        "        sys.exit(os.strerror(err))\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os._exit(0 if os.getpid() == 1 else 2)\n"
        "_, st = os.waitpid(pid, 0)\n"
        "sys.exit(0 if os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0 else 1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if proc.returncode == 0:
        return None
    detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
    return f"unprivileged PID namespaces restricted on this host ({detail})"


_PID_NS_SKIP = _probe_pid_namespace()
_NEEDS_PID_NS = pytest.mark.skipif(_PID_NS_SKIP is not None, reason=_PID_NS_SKIP or "")


def test_v2_routes_only_advisory_to_guest(tmp_path: Path) -> None:
    for pack in (FP2_INDEX, FP2_FAST):
        problem = build_fp2_problem(pack)
        work = StubWorker("agent", "rollout", problem.base_sha)
        witness = StubWorker("witness", "independent", problem.base_sha)
        llm = ScriptedChatClient(
            [
                _tool_turn("bash", {"cmd": shlex.join(problem.verifier.command)}, "c1"),
                _tool_turn("bench", {}, "c2"),
            ]
        )
        agent = LiveMicroVMAgent(
            problem=problem,
            worker=cast(RemoteWorkerClient, work),
            witness=cast(RemoteWorkerClient, witness),
            llm=llm,
            gate=PatchGuardGate(),
            ledger_root=tmp_path / pack,
            limits=AgentLimits(harness_profile="v2", max_turns=2, submit_on_exhaustion=False),
        )
        outcome = agent.run()
        reps = 2 if pack == FP2_INDEX else 3
        assert f"bench(reps={reps})" in str(llm.seen_messages[0][0])
        assert "seeded incumbent" not in str(llm.seen_messages[0][0])
        assert "Nothing executed" in str(llm.seen_messages[1])
        assert work.exec_calls == [
            bench_command(problem.base_sha, reps, 900, indexer=pack == FP2_INDEX)
        ]
        assert fp2_bound(problem) and outcome.receipt is None and not witness.verify_cmds


def test_guidance_scopes_bench_and_explains_seeded_baseline() -> None:
    for indexer in (True, False):
        text = bench_guidance(indexer=indexer, seeded=False)
        assert f"bench(reps={default_reps(indexer=indexer)})" in text
        assert "Skip the full bench_fp2_verifier.py driver" in text
        assert "Skip manual builds" not in text and "unit tests are fine" in text
        for unchecked in ("unit tests", "same_simd", "compile_circuit", "altered-proof refusals"):
            assert unchecked in text.split("not ", 1)[1]
        assert ("single-core and advisory" in text) == indexer
        assert "seeded" not in text
        seeded = bench_guidance(indexer=indexer, seeded=True)
        assert "compares with base_sha, not the seeded incumbent" in seeded
        assert "once before editing and once after" in seeded


def test_manual_bench_guidance() -> None:
    script = "scripts/bench_fp2_verifier.py"
    invocation = f"python3 -B {script} --profile verifier-indexer --reps 5"
    for prefix in ("", "cd /work/repo && time ", "git diff; timeout 900 ", "ls\n"):
        assert requests_full_bench({"cmd": prefix + invocation})
    assert requests_full_bench({"command": f"python {script} --profile=proved-fast"})
    for cmd in (None, f"cat {script}", f"grep -- --profile {script}", f"echo '{invocation}'"):
        assert not requests_full_bench({"cmd": cmd})


_INDEX = """
import os, select, shutil, signal, subprocess
from pathlib import Path
INDEX_BATCH = 2
V = Path('verifier/target/release/verifier')

def frozen(tree, index, root):
    assert index
    shutil.copytree(tree / 'verifier/src', root / 'verifier/src')
    shutil.copy(tree / 'build.sh', root)

def prepare(scratch, root):
    fixture = scratch / 'stored'
    fixture.mkdir()
    (fixture / 'ids').write_text('index')
    return fixture

def commands(x, root):
    assert (x / 'ids').read_text() == 'index'
    return [], [V]

class Runner:
    def __init__(self, timeout, scratch, root):
        self.root = root
    def run(self, cmd, budget):
        assert cmd == ['sh', 'advisory.sh', 'verifier'] and budget > 0
        # Match pinned FP2 Runner: own session, pidfd_open, killpg, os.wait4
        # setting p.returncode directly (never calling p.wait() or p.poll()).
        p = subprocess.Popen(cmd, cwd=self.root, start_new_session=True)
        fd = os.pidfd_open(p.pid)
        try:
            select.select([fd], [], [], budget)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status, _ = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            assert p.returncode == 0
        finally:
            os.close(fd)

def honest(run, cmd, cores, index=False):
    assert index and len(cores) == 1
    return [], float(subprocess.check_output(cmd, cwd=run.__self__.root))
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _lock_addr(base_parent: Path) -> bytes:
    scope = hashlib.sha256(
        os.path.realpath(base_parent).encode("utf-8", "surrogateescape")
    ).hexdigest()[:24]
    return bytes([0]) + f"swarmlab-ref-bench-{os.getuid()}-{scope}".encode("ascii")


def _wait_lock_free(base_parent: Path, timeout: float = 5.0) -> None:
    addr = _lock_addr(base_parent)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)
        try:
            sock.bind(addr)
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
        finally:
            sock.close()
        time.sleep(0.01)
    raise AssertionError("abstract bench lock was not released within timeout")


def _assert_flock_free_now(path: Path) -> None:
    with path.open("rb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _assert_flock_held_now(path: Path) -> None:
    with path.open("rb") as handle, pytest.raises(BlockingIOError):
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _children_of(parent_pid: int) -> list[int]:
    kids: list[int] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat_text = Path(f"/proc/{entry}/stat").read_text()
            ppid = int(stat_text.rpartition(")")[2].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        if ppid == parent_pid:
            kids.append(int(entry))
    return kids


def _find_holder_and_init(outer_pid: int, timeout: float = 5.0) -> tuple[int, int]:
    outer_ns = os.readlink(f"/proc/{outer_pid}/ns/pid")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for holder_pid in _children_of(outer_pid):
            for init_pid in _children_of(holder_pid):
                with contextlib.suppress(OSError):
                    if os.readlink(f"/proc/{init_pid}/ns/pid") != outer_ns:
                        return holder_pid, init_pid
        time.sleep(0.01)
    raise AssertionError(f"holder/init PID namespace pair not found under outer {outer_pid}")


def _setup(
    tmp_path: Path,
    reps: int = 1,
    timeout: int = 60,
    verifier_src: str = _INDEX,
    build_script: str | None = None,
) -> tuple[Path, str, list[str]]:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/bench_fp2_verifier.py").write_text(verifier_src)
    (repo / "verifier/src").mkdir(parents=True)
    (repo / "verifier/src/value").write_text("4")
    if build_script is None:
        build_script = r"""set -eu
out=verifier
[ "$out.$$" = verifier.advisory ]
flags="-C opt-level=3 -C codegen-units=1 -C panic=abort"
case "$flags" in *opt-level=1*codegen-units=16*incremental=*) ;; *) exit 1 ;; esac
inc=${flags#*incremental=}
if [ -f verifier/src/slow ]; then
  started="${inc%% *}/../started"
  echo $$ > "$started.tmp"; mv "$started.tmp" "$started"
  delay=$(cat verifier/src/slow); sleep "${delay:-2}"
fi
echo "$(cat verifier/src/value)" >> "${inc%% *}/builds"
mkdir -p verifier/target/release
printf '#!/bin/sh\necho %s\n' "$(cat verifier/src/value)" > verifier/target/release/verifier
chmod +x verifier/target/release/verifier
"""
    (repo / "build.sh").write_text(build_script)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-qm", "base")
    sha = _git(repo, "rev-parse", "HEAD")
    return repo, sha, _args(tmp_path, sha, reps, timeout)


def _args(tmp_path: Path, sha: str, reps: int, timeout: int) -> list[str]:
    args = shlex.split(bench_command(sha, reps, timeout, indexer=True))
    args[-4] = args[-4].replace("/tmp/reference-", f"{tmp_path}/reference-")
    return args


def _wait_for(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.02)


def _kill_group(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


def _mountinfo_lines() -> list[str]:
    return Path("/proc/self/mountinfo").read_text().splitlines()


def _zombies_under(parent_pid: int) -> list[int]:
    zombies: list[int] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            tail = Path(f"/proc/{entry}/stat").read_text().rpartition(")")[2].split()
            state, ppid = tail[0], int(tail[1])
        except (OSError, IndexError, ValueError):
            continue
        if ppid == parent_pid and state == "Z":
            zombies.append(int(entry))
    return zombies


@_NEEDS_PID_NS
def test_indexer_guest_uses_current_source_and_separate_cache(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    value = repo / "verifier/src/value"
    fast = tmp_path / f"reference-build-{sha}"
    fast.mkdir()
    (fast / "fv").write_text("untouched")
    for n, hit in ((3, 0), (2, 1), (1, 0)):
        value.write_text(str(n))
        output = subprocess.check_output(args, cwd=repo, text=True, timeout=10)
        assert "median_s 8.0" in output and f"median_s {2 * n}.0" in output
        assert f"baseline_cached {hit}" in output and "Advisory" in output
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        assert builds.read_text().splitlines() == (["4", "3", "2"] if hit else ["4", str(n)])
        if hit:
            (tmp_path / f"reference-index-v1-{sha}/verifier").write_text("corrupt")
    assert (fast / "fv").read_text() == "untouched"
    assert _git(repo, "status", "--porcelain") == "M verifier/src/value"


@_NEEDS_PID_NS
def test_wait4_runner_standin_uses_stock_popen_and_never_signals_reaped_pgid(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "reaped_killpg.log"
    verifier = f"""
import os, select, shutil, signal, subprocess
from pathlib import Path
INDEX_BATCH = 1
V = Path('verifier/target/release/verifier')
_LOG = Path({str(log_path)!r})
_reaped = set()
_orig_killpg = os.killpg

def _spy_killpg(pgid, sig):
    if pgid in _reaped:
        with _LOG.open('a') as f:
            f.write(f'{{pgid}} {{sig}}\\n')
    return _orig_killpg(pgid, sig)

os.killpg = _spy_killpg

def frozen(tree, index, root):
    assert subprocess.Popen.__module__ == 'subprocess' and subprocess.Popen.__name__ == 'Popen'
    shutil.copytree(tree / 'verifier/src', root / 'verifier/src')
    shutil.copy(tree / 'build.sh', root)

def prepare(scratch, root):
    fixture = scratch / 'stored'; fixture.mkdir(); (fixture / 'ids').write_text('index'); return fixture

def commands(x, root):
    return [], [V]

class Runner:
    def __init__(self, timeout, scratch, root):
        self.root = root
    def run(self, cmd, budget):
        assert subprocess.Popen.__module__ == 'subprocess' and subprocess.Popen.__name__ == 'Popen'
        p = subprocess.Popen(cmd, cwd=self.root, start_new_session=True)
        fd = os.pidfd_open(p.pid)
        try:
            select.select([fd], [], [], budget)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status, _ = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            _reaped.add(p.pid)
            assert p.returncode == 0
        finally:
            os.close(fd)

def honest(run, cmd, cores, index=False):
    return [], float(subprocess.check_output(cmd, cwd=run.__self__.root))
"""
    repo, _, args = _setup(tmp_path, verifier_src=verifier)
    res = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    assert parse_reference_bench_output(res.stdout) == (4.0, 4.0)
    assert not log_path.exists(), f"signalled already-reaped pgids: {log_path.read_text()}"


@_NEEDS_PID_NS
@pytest.mark.skipif(
    not _FLASHPROVE_VERIFIER.is_file(),
    reason=f"pinned flashprove clone absent at {_FLASHPROVE_VERIFIER}",
)
def test_real_pinned_flashprove_runner_wait4_lifecycle(tmp_path: Path) -> None:
    log_path = tmp_path / "real_reaped_killpg.log"
    verifier = f"""
import os, runpy, shutil, subprocess
from pathlib import Path
INDEX_BATCH = 1
V = Path('verifier/target/release/verifier')
_LOG = Path({str(log_path)!r})
_reaped = set()
_orig_wait4 = os.wait4
_orig_killpg = os.killpg

def _spy_wait4(pid, options):
    res = _orig_wait4(pid, options)
    if res[0] > 0:
        _reaped.add(res[0])
    return res

def _spy_killpg(pgid, sig):
    if pgid in _reaped:
        with _LOG.open('a') as f:
            f.write(f'{{pgid}} {{sig}}\\n')
    return _orig_killpg(pgid, sig)

os.wait4 = _spy_wait4
os.killpg = _spy_killpg
_real = runpy.run_path({str(_FLASHPROVE_VERIFIER)!r})
Runner = _real['Runner']

def frozen(tree, index, root):
    assert subprocess.Popen.__module__ == 'subprocess' and subprocess.Popen.__name__ == 'Popen'
    shutil.copytree(tree / 'verifier/src', root / 'verifier/src')
    shutil.copy(tree / 'build.sh', root)

def prepare(scratch, root):
    fixture = scratch / 'stored'; fixture.mkdir(); (fixture / 'ids').write_text('index'); return fixture

def commands(x, root):
    return [], [V]

def honest(run, cmd, cores, index=False):
    rc, out, _ = run(cmd, cpus=cores, budget=10)
    assert rc == 0
    return [], float(out.strip())
"""
    repo, _, args = _setup(tmp_path, verifier_src=verifier)
    res = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    assert parse_reference_bench_output(res.stdout) == (4.0, 4.0)
    assert not log_path.exists(), f"real Runner signalled reaped pgids: {log_path.read_text()}"


@_NEEDS_PID_NS
def test_overlapping_benches_never_publish_a_candidate_as_baseline(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    (repo / "verifier/src/value").write_text("3")
    (repo / "verifier/src/slow").touch()
    procs = [
        subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(3)
    ]
    results = [proc.communicate(timeout=40) for proc in procs]
    assert [proc.returncode for proc in procs] == [0, 0, 0], results
    assert all(parse_reference_bench_output(out) == (6.0, 8.0) for out, _ in results)
    assert sorted("baseline_cached 1" in out for out, _ in results) == [False, True, True]
    assert "echo 4" in (tmp_path / f"reference-index-v1-{sha}/verifier").read_text()
    builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
    assert builds.read_text().split() == ["4", "3", "3", "3"]
    assert not list(tmp_path.glob("reference-bench-run-*"))


@_NEEDS_PID_NS
def test_lock_wait_is_bounded_and_released_on_sigterm(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)
    try:
        sock.bind(_lock_addr(tmp_path))
        blocked = subprocess.run(
            _args(tmp_path, sha, 1, 8), cwd=repo, capture_output=True, text=True, timeout=15
        )
    finally:
        sock.close()
    assert blocked.returncode == 1 and not blocked.stdout
    assert "waiting for an earlier bench to exit" in blocked.stderr
    assert "bench deadline exceeded waiting for an earlier bench to exit" in blocked.stderr
    assert "compiled and timed nothing" in blocked.stderr
    assert not (tmp_path / f"reference-{sha}").exists()

    (repo / "verifier/src/slow").write_text("10")
    proc = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_for(tmp_path / "started")
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=10)
    assert proc.returncode == 124
    _wait_lock_free(tmp_path)
    assert not list(tmp_path.glob("reference-bench-run-*"))
    (repo / "verifier/src/slow").unlink()
    output = subprocess.check_output(args, cwd=repo, text=True, timeout=10)
    assert parse_reference_bench_output(output) == (8.0, 8.0)


@_NEEDS_PID_NS
def test_exit_code_output_and_timeout_kill_escalation(tmp_path: Path) -> None:
    # 1. Exact non-zero exit code and stderr propagate cleanly and release lock.
    exit42_verifier = """
import shutil, sys
from pathlib import Path
INDEX_BATCH = 1
V = Path('verifier/target/release/verifier')
def frozen(tree, index, root):
    print('stderr-marker-42', file=sys.stderr, flush=True)
    sys.exit(42)
def prepare(scratch, root): return None
def commands(x, root): return [], [V]
class Runner:
    def __init__(self, timeout, scratch, root): pass
    def run(self, cmd, budget): pass
def honest(run, cmd, cores, index=False): return [], 1.0
"""
    repo, _, args = _setup(tmp_path, verifier_src=exit42_verifier)
    failed = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=15)
    assert failed.returncode == 42
    assert "stderr-marker-42" in failed.stderr
    _wait_lock_free(tmp_path)

    # 2. Outer timeout -k 1 escalates to SIGKILL when bench + compiler ignore SIGTERM.
    tdir = tmp_path / "escalate"
    tdir.mkdir()
    lock_file = tdir / "stubborn.lock"
    started = tdir / "stubborn.started"
    stubborn = tdir / "stubborn_compiler.py"
    stubborn.write_text(
        "import fcntl, os, pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "lock_p, start_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
        "fd = os.open(lock_p, os.O_CREAT | os.O_RDWR, 0o600)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "start_p.touch()\n"
        "time.sleep(60)\n"
    )
    stubborn_verifier = f"""
import shutil, signal, subprocess, sys, time
from pathlib import Path
INDEX_BATCH = 2
V = Path('verifier/target/release/verifier')
def frozen(tree, index, root):
    shutil.copytree(tree / 'verifier/src', root / 'verifier/src')
    shutil.copy(tree / 'build.sh', root)
def prepare(scratch, root):
    fixture = scratch / 'stored'; fixture.mkdir(); (fixture / 'ids').write_text('index'); return fixture
def commands(x, root):
    return [], [V]
class Runner:
    def __init__(self, timeout, scratch, root):
        self.root = root
    def run(self, cmd, budget):
        if (self.root / 'verifier/src/slow').exists():
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            subprocess.Popen(
                [{sys.executable!r}, '-B', {str(stubborn)!r}, {str(lock_file)!r}, {str(started)!r}],
                start_new_session=True,
                close_fds=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(60)
        assert subprocess.run(cmd, cwd=self.root).returncode == 0
def honest(run, cmd, cores, index=False):
    return [], float(subprocess.check_output(cmd, cwd=run.__self__.root))
"""
    repo2, sha2, _ = _setup(tdir, reps=1, timeout=7, verifier_src=stubborn_verifier)
    (repo2 / "verifier/src/slow").touch()
    # bench_command(sha2, 1, 7) -> timeout -k 1 4 python3 ...
    short_args = _args(tdir, sha2, 1, 7)
    proc = subprocess.run(short_args, cwd=repo2, capture_output=True, text=True, timeout=15)
    assert proc.returncode in (137, -signal.SIGKILL)
    _wait_lock_free(tdir)
    assert started.exists()
    _assert_flock_free_now(lock_file)
    (repo2 / "verifier/src/slow").unlink()
    ok = subprocess.run(
        _args(tdir, sha2, 1, 15), cwd=repo2, capture_output=True, text=True, timeout=15
    )
    assert ok.returncode == 0, ok.stderr
    assert parse_reference_bench_output(ok.stdout) == (8.0, 8.0)


@_NEEDS_PID_NS
@pytest.mark.parametrize("target", ["outer", "init", "both"])
def test_sigkill_outer_init_or_both_kills_compiler_before_lock_release(
    tmp_path: Path, target: str
) -> None:
    compiler_lock = tmp_path / "compiler.lock"
    compiler_started = tmp_path / "compiler.started"
    compiler_script = tmp_path / "fake_compiler.py"
    compiler_script.write_text(
        "import fcntl, os, pathlib, sys, time\n"
        "lock_p, start_p, builds_p = map(pathlib.Path, sys.argv[1:4])\n"
        "fd = os.open(lock_p, os.O_CREAT | os.O_RDWR, 0o600)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "start_p.touch()\n"
        "time.sleep(0.5)\n"
        "with builds_p.open('a') as f:\n"
        "    f.write('ORPHAN\\n')\n"
        "time.sleep(60)\n"
    )
    build_script = f"""set -eu
out=verifier
flags="-C opt-level=3 -C codegen-units=1 -C panic=abort"
inc=${{flags#*incremental=}}
builds="${{inc%% *}}/builds"
if [ -f verifier/src/slow ]; then
  {shlex.quote(sys.executable)} -B {shlex.quote(str(compiler_script))} {shlex.quote(str(compiler_lock))} {shlex.quote(str(compiler_started))} "$builds"
fi
echo 4 >> "$builds"
mkdir -p verifier/target/release
printf '#!/bin/sh\\necho 4\\n' > verifier/target/release/verifier
chmod +x verifier/target/release/verifier
"""
    repo, sha, args = _setup(tmp_path, build_script=build_script)
    (repo / "verifier/src/slow").touch()
    mounts_before = _mountinfo_lines()
    guest = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for(compiler_started)
        _assert_flock_held_now(compiler_lock)
        _, init_pid = _find_holder_and_init(guest.pid)
        if target == "outer":
            guest.kill()
            guest.wait(timeout=10)
        elif target == "init":
            os.kill(init_pid, signal.SIGKILL)
            assert guest.wait(timeout=10) == 137
        else:
            guest.kill()
            with contextlib.suppress(ProcessLookupError):
                os.kill(init_pid, signal.SIGKILL)
            guest.wait(timeout=10)

        # Exclusion proof: the instant the abstract lock is acquirable, the
        # compiler inside the PID namespace MUST already be dead (no polling).
        _wait_lock_free(tmp_path)
        _assert_flock_free_now(compiler_lock)
        (repo / "verifier/src/slow").unlink()
        retry = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=20)
        assert retry.returncode == 0, retry.stderr
        assert parse_reference_bench_output(retry.stdout) == (8.0, 8.0)
        time.sleep(0.6)
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        assert builds.read_text() == "4\n4\n"
    finally:
        if guest.poll() is None:
            guest.kill()
            guest.wait(timeout=10)
    assert not list(tmp_path.glob("reference-bench-run-*"))
    assert _mountinfo_lines() == mounts_before
    assert not _zombies_under(os.getpid())


@_NEEDS_PID_NS
@pytest.mark.parametrize("target", ["outer", "init", "both"])
def test_detached_grandchild_with_close_fds_killed_by_pid_namespace(
    tmp_path: Path, target: str
) -> None:
    gc_lock = tmp_path / "gc.lock"
    gc_started = tmp_path / "gc.started"
    gc_script = tmp_path / "grandchild.py"
    gc_script.write_text(
        "import fcntl, os, pathlib, sys, time\n"
        "lock_p, start_p, builds_p = map(pathlib.Path, sys.argv[1:4])\n"
        "fd = os.open(lock_p, os.O_CREAT | os.O_RDWR, 0o600)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "start_p.touch()\n"
        "time.sleep(0.5)\n"
        "with builds_p.open('a') as f:\n"
        "    f.write('ORPHAN\\n')\n"
        "time.sleep(60)\n"
    )
    spawn_script = tmp_path / "spawn_gc.py"
    spawn_script.write_text(
        "import subprocess, sys, time\n"
        "subprocess.Popen(\n"
        "    [sys.executable, '-B', sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]],\n"
        "    start_new_session=True,\n"
        "    close_fds=True,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "time.sleep(60)\n"
    )
    build_script = f"""set -eu
out=verifier
flags="-C opt-level=3 -C codegen-units=1 -C panic=abort"
inc=${{flags#*incremental=}}
builds="${{inc%% *}}/builds"
if [ -f verifier/src/slow ]; then
  {shlex.quote(sys.executable)} -B {shlex.quote(str(spawn_script))} {shlex.quote(str(gc_script))} {shlex.quote(str(gc_lock))} {shlex.quote(str(gc_started))} "$builds"
fi
echo 4 >> "$builds"
mkdir -p verifier/target/release
printf '#!/bin/sh\\necho 4\\n' > verifier/target/release/verifier
chmod +x verifier/target/release/verifier
"""
    repo, sha, args = _setup(tmp_path, build_script=build_script)
    (repo / "verifier/src/slow").touch()
    guest = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for(gc_started)
        _assert_flock_held_now(gc_lock)
        _, init_pid = _find_holder_and_init(guest.pid)
        if target == "outer":
            guest.kill()
            guest.wait(timeout=10)
        elif target == "init":
            os.kill(init_pid, signal.SIGKILL)
            assert guest.wait(timeout=10) == 137
        else:
            guest.kill()
            with contextlib.suppress(ProcessLookupError):
                os.kill(init_pid, signal.SIGKILL)
            guest.wait(timeout=10)

        _wait_lock_free(tmp_path)
        _assert_flock_free_now(gc_lock)
        (repo / "verifier/src/slow").unlink()
        retry = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=20)
        assert retry.returncode == 0, retry.stderr
        assert parse_reference_bench_output(retry.stdout) == (8.0, 8.0)
        time.sleep(0.6)
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        assert builds.read_text() == "4\n4\n"
    finally:
        if guest.poll() is None:
            guest.kill()
            guest.wait(timeout=10)
    assert not list(tmp_path.glob("reference-bench-run-*"))


@_NEEDS_PID_NS
@pytest.mark.parametrize("action", ["unlink", "rename", "symlink", "dir", "fifo"])
def test_lock_file_tampering_during_active_bench_never_breaks_exclusion(
    tmp_path: Path, action: str
) -> None:
    repo, _, args = _setup(tmp_path)
    (repo / "verifier/src/slow").write_text("1.5")
    first = subprocess.Popen(
        args, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        _wait_for(tmp_path / "started")
        active = set(tmp_path.glob("reference-bench-run-*"))
        assert active
        # No filesystem lock file exists; creating/renaming/removing one cannot break exclusion.
        lock_file = tmp_path / f"reference-bench-lock-{os.getuid()}"
        assert not os.path.lexists(lock_file)
        if action == "unlink":
            lock_file.write_text("decoy")
            lock_file.unlink()
        elif action == "rename":
            lock_file.write_text("decoy")
            lock_file.rename(tmp_path / "moved-lock")
        elif action == "symlink":
            lock_file.symlink_to(tmp_path / "outside-target")
        elif action == "dir":
            lock_file.mkdir()
        else:
            os.mkfifo(lock_file, 0o600)

        (repo / "verifier/src/slow").unlink()
        second = subprocess.Popen(
            args, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        time.sleep(0.3)
        assert first.poll() is None
        assert active <= set(tmp_path.glob("reference-bench-run-*"))
        out2, err2 = second.communicate(timeout=20)
        out1, err1 = first.communicate(timeout=20)
    finally:
        if first.poll() is None:
            first.kill()
            first.wait(timeout=5)
    assert "waiting for an earlier bench to exit" in err2
    assert first.returncode == 0, err1
    assert second.returncode == 0, err2
    assert parse_reference_bench_output(out1) == (8.0, 8.0)
    assert parse_reference_bench_output(out2) == (8.0, 8.0)


@_NEEDS_PID_NS
def test_no_leaked_descriptors_mounts_or_zombies(tmp_path: Path) -> None:
    fd_report = tmp_path / "fds.txt"
    orphan_done = tmp_path / "orphan.done"
    hold_flag = tmp_path / "hold.flag"
    hold_flag.touch()
    inspect_script = tmp_path / "inspect_env.py"
    inspect_script.write_text(
        "import os, pathlib, subprocess, sys, time\n"
        "fd_out, done_p, hold_p = map(pathlib.Path, sys.argv[1:4])\n"
        "fds = sorted(int(x) for x in os.listdir('/proc/self/fd'))\n"
        "leaked = []\n"
        "for fd in [f for f in fds if f > 2]:\n"
        "    try:\n"
        "        target = os.readlink(f'/proc/self/fd/{fd}')\n"
        "    except OSError:\n"
        "        continue\n"
        "    if not target.endswith('/fd'):\n"
        "        leaked.append(f'{fd}:{target}')\n"
        "fd_out.write_text(','.join(leaked))\n"
        "subprocess.Popen(\n"
        "    [sys.executable, '-B', '-c', f'import pathlib; pathlib.Path({str(done_p)!r}).touch()'],\n"
        "    start_new_session=True,\n"
        "    close_fds=True,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "deadline = time.monotonic() + 5.0\n"
        "while hold_p.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
    )
    build_script = f"""set -eu
out=verifier
flags="-C opt-level=3 -C codegen-units=1 -C panic=abort"
{shlex.quote(sys.executable)} -B {shlex.quote(str(inspect_script))} {shlex.quote(str(fd_report))} {shlex.quote(str(orphan_done))} {shlex.quote(str(hold_flag))}
mkdir -p verifier/target/release
printf '#!/bin/sh\\necho 4\\n' > verifier/target/release/verifier
chmod +x verifier/target/release/verifier
"""
    repo, _, args = _setup(tmp_path, build_script=build_script)
    mounts_before = _mountinfo_lines()
    proc = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for(orphan_done)
        _, init_pid = _find_holder_and_init(proc.pid)
        # Give PID 1 (init) a brief moment to reap the exited detached orphan
        # while bench is still running, and assert zero zombies under init.
        deadline = time.monotonic() + 3.0
        while _zombies_under(init_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _zombies_under(init_pid), "PID 1 failed to reap detached orphan"
        hold_flag.unlink()
        out, err = proc.communicate(timeout=15)
    finally:
        if hold_flag.exists():
            hold_flag.unlink()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode == 0, err
    assert parse_reference_bench_output(out) == (8.0, 8.0)
    assert fd_report.read_text() == "", f"leaked fds into compiler: {fd_report.read_text()}"
    assert _mountinfo_lines() == mounts_before
    assert not _zombies_under(os.getpid())


def test_refuses_clearly_when_pid_namespace_unavailable(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    # Simulate a runtime where unshare(CLONE_NEWPID) returns EPERM.
    args[-4] = args[-4].replace(
        "_unshare_fn = _LIBC.unshare",
        "_unshare_fn = lambda _flags: (ctypes.set_errno(errno.EPERM), -1)[1]",
    )
    res = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=15)
    assert res.returncode != 0 and not res.stdout
    assert "bench requires Linux PID namespace isolation" in res.stderr
    assert not (tmp_path / f"reference-{sha}").exists()
    _wait_lock_free(tmp_path)


@_NEEDS_PID_NS
def test_waiting_bench_never_kills_a_live_bench(tmp_path: Path) -> None:
    repo, _, args = _setup(tmp_path)
    (repo / "verifier/src/slow").write_text("2")
    first = subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, text=True)
    _wait_for(tmp_path / "started")
    (repo / "verifier/src/slow").unlink()
    second = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=40)
    assert "waiting for an earlier bench" in second.stderr
    assert parse_reference_bench_output(first.communicate(timeout=20)[0]) == (8.0, 8.0)
    assert first.returncode == second.returncode == 0


@_NEEDS_PID_NS
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("name", ["source", "incremental-v1"])
@pytest.mark.parametrize("kind", ["file", "symlink", "dangling", "readonly"])
def test_bad_leftover_state_recovers(tmp_path: Path, kind: str, name: str, warm: bool) -> None:
    repo, sha, args = _setup(tmp_path)
    if warm:
        subprocess.check_output(args, cwd=repo, timeout=10)
    path = tmp_path / f"reference-{name}-{sha}"
    if path.exists():
        path.rename(tmp_path / "previous")
    outside = tmp_path / "outside"
    (outside / "sub").mkdir(parents=True)
    (outside / "sub/keep").write_text("keep")
    (outside / "sub").chmod(0o500)
    outside.chmod(0o500)
    if kind == "file":
        path.write_text("junk")
    elif kind == "readonly":
        (path / "sub").mkdir(parents=True)
        (path / "sub/link").symlink_to(outside)
        (path / "sub").chmod(0o500)
        path.chmod(0o500)
    else:
        path.symlink_to(outside if kind == "symlink" else tmp_path / "missing")
    try:
        for _ in range(2):
            output = subprocess.check_output(args, cwd=repo, text=True, timeout=10)
            assert parse_reference_bench_output(output) == (8.0, 8.0)
        incremental = tmp_path / f"reference-incremental-v1-{sha}"
        assert incremental.is_dir() and not incremental.is_symlink()
        assert not (tmp_path / "missing").exists()
        assert [p.name for p in outside.rglob("*")] == ["sub", "keep"]
        assert outside.stat().st_mode & 0o777 == 0o500
        assert (outside / "sub").stat().st_mode & 0o777 == 0o500
        assert not list(tmp_path.glob("reference-bench-run-*"))
    finally:
        outside.chmod(0o700)
        (outside / "sub").chmod(0o700)


@_NEEDS_PID_NS
def test_default_reps_pair_and_single_rep_spread_is_not_zero(tmp_path: Path) -> None:
    assert default_reps(indexer=True) == 2 and default_reps(indexer=False) == 3
    repo, sha, args = _setup(tmp_path)
    (repo / "verifier/src/value").write_text("3")
    single = subprocess.check_output(args, cwd=repo, text=True, timeout=10)
    assert single.count("spread_s n/a") == 2 and "spread_s 0.0" not in single
    paired = subprocess.check_output(_args(tmp_path, sha, 2, 60), cwd=repo, text=True, timeout=10)
    assert paired.count("spread_s 0.0") == 2 and "n/a" not in paired
    for output in (single, paired):
        assert parse_reference_bench_output(output) == (6.0, 8.0)


@_NEEDS_PID_NS
def test_sweep_removes_abandoned_runs_but_not_an_active_one(tmp_path: Path) -> None:
    repo, _, args = _setup(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").touch()
    stale = tmp_path / "reference-bench-run-stale"
    (stale / "logs").mkdir(parents=True)
    (stale / "logs/link").symlink_to(outside)
    (stale / "logs").chmod(0o500)
    (tmp_path / "reference-bench-run-link").symlink_to(outside)
    (repo / "verifier/src/slow").touch()
    first = subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, text=True)
    _wait_for(tmp_path / "started")
    active = set(tmp_path.glob("reference-bench-run-*"))
    assert active and not {p.name for p in active} & {stale.name, "reference-bench-run-link"}
    second = subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, text=True)
    time.sleep(0.5)
    assert first.poll() is None and active <= set(tmp_path.glob("reference-bench-run-*"))
    for proc in (first, second):
        assert parse_reference_bench_output(proc.communicate(timeout=20)[0]) == (8.0, 8.0)
    assert (outside / "keep").exists() and not list(tmp_path.glob("reference-bench-run-*"))


@_NEEDS_PID_NS
def test_unrelated_process_holding_parent_dir_flock_is_untouched(tmp_path: Path) -> None:
    repo, sha, _ = _setup(tmp_path)
    holder_script = tmp_path / "hold_parent_flock.py"
    pid_file = tmp_path / "unrelated.pid"
    holder_script.write_text(
        "import fcntl, os, pathlib, subprocess, sys\n"
        "target, pid_path = sys.argv[1], pathlib.Path(sys.argv[2])\n"
        "fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-B', '-c', 'import time; time.sleep(60)'],\n"
        "    pass_fds=(fd,), start_new_session=True,\n"
        ")\n"
        "tmp = pid_path.with_suffix('.tmp')\n"
        "tmp.write_text(str(child.pid))\n"
        "tmp.rename(pid_path)\n"
    )
    subprocess.run(
        [sys.executable, "-B", str(holder_script), str(tmp_path), str(pid_file)],
        check=True,
        timeout=10,
    )
    unrelated_pid = int(pid_file.read_text())
    try:
        os.kill(unrelated_pid, 0)
        result = subprocess.run(
            _args(tmp_path, sha, 1, 10), cwd=repo, capture_output=True, text=True, timeout=15
        )
        os.kill(unrelated_pid, 0)
        assert result.returncode == 0, result.stderr
        assert parse_reference_bench_output(result.stdout) == (8.0, 8.0)
    finally:
        _kill_group(unrelated_pid)
