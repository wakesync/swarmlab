"""A new bench must not start while any process of an earlier, killed bench can still run."""

import contextlib
import inspect
import os
import runpy
import shlex
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts.fp2 import FP2_INDEX
from swarmlab.harness.live_agent import (
    AgentLimits,
    ExecResult,
    LiveMicroVMAgent,
    RemoteWorkerClient,
)
from swarmlab.harness.reference_bench import bench_command
from test_indexer_bench import (
    _NEEDS_PID_NS,
    _children_of,
    _find_holder_and_init,
    _setup,
    _wait_for,
)
from test_reference_bench_cache import local_bench_args
from test_two_stage_witness import ScriptedChatClient, StubWorker, _tool_turn

pytestmark = [pytest.mark.slow, _NEEDS_PID_NS]
_SHA = "a" * 40
_REPEATS = 20

# Replaces the bench body. Both runs share the real lock, holder and init code.
_BODY = """
ROOT = pathlib.Path(ROOT_DIR)

def write_until(stop):
    fd = os.open(ROOT / 'log', os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    while time.monotonic() < stop:
        os.write(fd, b'x')
        time.sleep(0.0002)
    os.close(fd)

def stall(name):
    if name == STAGE:
        (ROOT / 'ready').touch()
        while not (ROOT / 'killed').exists():
            write_until(time.monotonic() + 0.001)
        write_until(time.monotonic() + 0.1)

def admitted():
    if STAGE == 'second':
        size = (ROOT / 'log').stat().st_size
        (ROOT / 'admitted').write_text(str(size))

def body():
    if STAGE == 'running':
        for _ in range(12):
            if os.fork() == 0:
                os.setsid()
                write_until(time.monotonic() + 20)
                os._exit(0)
        while not (ROOT / 'log').exists():
            time.sleep(0.001)
        (ROOT / 'ready').touch()
        time.sleep(20)

_run_in_pid_namespace(body)
"""
_HOOKS = {
    "    sock = acquire_lock()\n": "    sock = acquire_lock()\n    admitted()\n",
    "    os.setsid()\n\n": "    os.setsid()\n    stall('holder')\n\n",
    "    if os.getpid() != 1:\n": "    stall('unarmed')\n    if os.getpid() != 1:\n",
    "    bench_pid = os.fork()\n": "    stall('armed')\n    bench_pid = os.fork()\n",
    # Poll fast enough to see a lock that is released before its namespace is gone.
    "time.sleep(0.05)": "time.sleep(0.0005)",
}


def _guest(root: Path, stage: str) -> list[str]:
    args = local_bench_args(root, _SHA, 1, 60)
    text = args[-4]
    for old, new in _HOOKS.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    body = _BODY.replace("ROOT_DIR", repr(str(root))).replace("STAGE", repr(stage))
    call = "\n_run_in_pid_namespace(run_bench)\n"
    assert text.count(call) == 1
    args[-4] = text.replace(call, body)
    return args[args.index("python3") :]


def _spawn(args: list[str], cwd: Path) -> subprocess.Popen[str]:
    return subprocess.Popen(
        args, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )


def _kill(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def _late_writes(root: Path, stage: str, victims: tuple[str, ...], flip: bool) -> int:
    """Bytes written by the first run after the second one passed admission."""
    root.mkdir()
    first = _spawn(_guest(root, stage), root)
    second = None
    try:
        _wait_for(root / "ready")
        second = _spawn(_guest(root, "second"), root)
        assert second.stderr is not None
        assert "waiting for an earlier bench" in second.stderr.readline()
        pids = {"outer": first.pid}
        if stage == "holder":
            (pids["holder"],) = _children_of(first.pid)
        else:
            pids["holder"], pids["init"] = _find_holder_and_init(first.pid)
        if stage == "running":
            (pids["bench"],) = _children_of(pids["init"])
        for victim in reversed(victims) if flip else victims:
            _kill(pids[victim])
        (root / "killed").touch()
        _, err = second.communicate(timeout=30)
        assert second.returncode == 0, err
        first.communicate(timeout=30)
        time.sleep(0.05)
        return (root / "log").stat().st_size - int((root / "admitted").read_text())
    finally:
        for proc in (first, second):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=10)


_ROLES = {
    "holder": ("outer", "holder"),
    "unarmed": ("outer", "holder", "init"),
    "armed": ("outer", "holder", "init"),
    "running": ("outer", "holder", "init", "bench"),
}
_CASES = [
    (stage, victims)
    for stage, roles in _ROLES.items()
    for victims in [
        *((role,) for role in roles),
        *((a, b) for i, a in enumerate(roles) for b in roles[i + 1 :]),
    ]
]


@pytest.mark.parametrize(
    ("stage", "victims"), _CASES, ids=[f"{stage}-{'+'.join(v)}" for stage, v in _CASES]
)
def test_no_write_after_admission(tmp_path: Path, stage: str, victims: tuple[str, ...]) -> None:
    def once(i: int) -> int:
        return _late_writes(tmp_path / str(i), stage, victims, bool(i % 2))

    with ThreadPoolExecutor(4) as pool:
        late = list(pool.map(once, range(_REPEATS)))
    assert not any(late), f"{sum(map(bool, late))}/{_REPEATS} runs wrote after admission: {late}"


def test_leftover_that_never_exits_fails_at_the_deadline_unsignalled(tmp_path: Path) -> None:
    args = _guest(tmp_path, "running")
    # An init with no parent-death signal outlives its holder.
    armed = "if _prctl_fn(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:"
    assert args[-4].count(armed) == 1
    args[-4] = args[-4].replace(armed, "if False:")
    first = _spawn(args, tmp_path)
    init = None
    try:
        _wait_for(tmp_path / "ready")
        holder, init = _find_holder_and_init(first.pid)
        _kill(holder)
        first.wait(timeout=10)  # the leftover still holds the stderr pipe
        blocked = subprocess.run(
            local_bench_args(tmp_path, _SHA, 1, 8),
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert blocked.returncode == 1 and not blocked.stdout
        assert "waiting for leftover processes of a killed earlier bench" in blocked.stderr
        assert "compiled and timed nothing" in blocked.stderr
        assert not list(tmp_path.glob("reference-*"))
        assert _children_of(init), "the leftover must not be signalled"
    finally:
        if init is not None:
            _kill(init)
        if first.poll() is None:
            first.kill()
            first.communicate(timeout=10)


def test_unrelated_nested_namespaces_are_ignored(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    # A live bench for a different cache root, and a namespace that is not a bench.
    bench = _spawn(_guest(other, "running"), other)
    plain = tmp_path / "plain.ready"
    flags = "0x20000000 if os.getuid() == 0 else 0x30000000"
    code = (
        "import ctypes, os, pathlib, time\n"
        f"assert ctypes.CDLL(None).unshare({flags}) == 0\n"
        "if os.fork() == 0:\n"
        "    assert os.getpid() == 1\n"
        f"    pathlib.Path({str(plain)!r}).touch()\n"
        "    time.sleep(30)\n"
        "    os._exit(0)\n"
        "os.wait()\n"
    )
    container = _spawn(["python3", "-I", "-c", code], tmp_path)
    inits: list[int] = []
    try:
        _wait_for(other / "ready")
        _wait_for(plain)
        inits = [_find_holder_and_init(bench.pid)[1], *_children_of(container.pid)]
        assert len(inits) == 2
        repo, _, args = _setup(tmp_path)
        done = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=20)
        assert done.returncode == 0, done.stderr
        assert "waiting" not in done.stderr
        assert bench.poll() is None and container.poll() is None
    finally:
        for pid in inits:
            _kill(pid)
        for proc in (bench, container):
            proc.kill()
            proc.communicate(timeout=10)


@pytest.mark.parametrize(
    ("entry", "blocked"),
    [
        (("MARK", "S (sleeping)", "9\t1"), "leftover processes of a killed earlier bench"),
        (("MARK", "D (disk sleep)", "9\t1"), "leftover processes of a killed earlier bench"),
        (("MARK", "Z (zombie)", "9\t1"), None),
        (("MARK", "S (sleeping)", "9\t4"), None),  # a descendant: its init decides
        (("MARK", "S (sleeping)", "9\t7\t1"), None),  # a bench inside a container
        (("MARK", "S (sleeping)", "9"), None),  # a waiting bench
        (("python3", "S (sleeping)", "9\t1"), None),
        ("vanished", None),
        ("unreadable", "cannot check for earlier bench processes"),
        ("hidepid", "cannot check for earlier bench processes"),
    ],
)
def test_process_scan(
    tmp_path: Path, entry: str | tuple[str, str, str], blocked: str | None
) -> None:
    repo, sha, _ = _setup(tmp_path)
    args = local_bench_args(tmp_path, sha, 1, 8, indexer=True)
    proc = tmp_path / "proc"

    def status(pid: str, name: str, state: str, nspid: str) -> Path:
        path = proc / pid / "status"
        path.parent.mkdir(parents=True)
        path.write_text(f"Name:\t{name}\nState:\t{state}\nNSpid:\t{nspid}\n")
        return path

    status("self", "MARK", "R (running)", "8")
    options = "rw,hidepid=invisible" if entry == "hidepid" else "rw"
    (proc / "self/mounts").write_text(f"proc /proc proc {options} 0 0\n")
    if entry == "vanished":
        (proc / "9").mkdir()
    elif entry == "unreadable":
        if os.getuid() == 0:
            pytest.skip("root reads everything")
        status("9", "MARK", "S (sleeping)", "9\t1").chmod(0)
    elif not isinstance(entry, str):
        status("9", *entry)
    old = "PROC = '/proc'\n"
    assert args[-4].count(old) == 1
    # The fixture spells the lock-specific name as MARK.
    args[-4] = args[-4].replace(old, f"PROC = {str(proc)!r}\nMARK = b'MARK'\n")
    done = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=15)
    if blocked is None:
        assert done.returncode == 0, done.stderr
    else:
        assert done.returncode == 1 and not done.stdout
        assert blocked in done.stderr and "compiled and timed nothing" in done.stderr
        assert not (tmp_path / f"reference-{sha}").exists()


def test_guest_check_script_matches_the_generated_command() -> None:
    # Composed and compiled only: the script itself is for a spare guest.
    path = Path(__file__).parents[1] / "scripts/check_bench_guest.py"
    script = runpy.run_path(str(path))
    guest = shlex.split(bench_command(_SHA, 1, 900, indexer=True))
    assert guest[0] == "timeout" and guest[3].isdigit() and guest[4] == "python3"
    assert guest[-4].count(script["ENTRY"]) == 1
    compile(guest[-4].replace(script["ENTRY"], inspect.getsource(script["probe"])), "x", "exec")


def test_unverified_id_mapping_is_an_ordinary_tool_message(tmp_path: Path) -> None:
    problem = build_fp2_problem(FP2_INDEX)

    class Guest(StubWorker):
        def exec(self, session_id: str, cmd: str, *, timeout_s: int = 120) -> ExecResult:
            self.exec_calls.append(cmd)
            if len(self.exec_calls) > 1:
                return ExecResult(exit_code=0, stdout="still working\n", stderr="", elapsed_ms=1.0)
            assert "ALLOW_UNMAPPED_IDS = False" in cmd
            args = local_bench_args(tmp_path, problem.base_sha, 2, 60, indexer=True)
            blocked = "def _write_id_map(path, content):\n"
            args[-4] = (
                args[-4]
                .replace("ALLOW_UNMAPPED_IDS = True", "ALLOW_UNMAPPED_IDS = False")
                .replace(blocked, blocked + "    raise PermissionError(errno.EPERM, 'blocked')\n")
            )
            done = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=15)
            return ExecResult(done.returncode, done.stdout, done.stderr, 1.0)

    work = Guest("agent", "rollout", problem.base_sha)
    witness = StubWorker("witness", "independent", problem.base_sha)
    llm = ScriptedChatClient(
        [_tool_turn("bench", {}, "c1"), _tool_turn("bash", {"cmd": "true"}, "c2")]
    )
    outcome = LiveMicroVMAgent(
        problem=problem,
        worker=cast(RemoteWorkerClient, work),
        witness=cast(RemoteWorkerClient, witness),
        llm=llm,
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        limits=AgentLimits(harness_profile="v2", max_turns=3, submit_on_exhaustion=False),
    ).run()
    seen = str(llm.seen_messages[1])
    assert "could not verify the uid/gid mapping" in seen
    assert "not a problem with your change" in seen
    assert "still working" in str(llm.seen_messages[2])
    assert outcome.turns == 3 and outcome.tool_calls == 3
    assert outcome.receipt is None and not outcome.screen_rejected and not outcome.unknown_calls
    assert not list(tmp_path.glob("reference-*"))
