"""Tiny synthetic guest: no network, Rust toolchain, VM or proof corpus needed."""

import contextlib
import fcntl
import os
import shlex
import signal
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
import os, shutil, signal, subprocess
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
        # Like the pinned Runner: own session, default close_fds, group kill.
        p = subprocess.Popen(cmd, cwd=self.root, start_new_session=True)
        try:
            assert p.wait() == 0
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()

def honest(run, cmd, cores, index=False):
    assert index and len(cores) == 1
    return [], float(subprocess.check_output(cmd, cwd=run.__self__.root))
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _setup(tmp_path: Path, reps: int = 1, timeout: int = 60) -> tuple[Path, str, list[str]]:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/bench_fp2_verifier.py").write_text(_INDEX)
    (repo / "verifier/src").mkdir(parents=True)
    (repo / "verifier/src/value").write_text("4")
    script = r"""set -eu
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
    (repo / "build.sh").write_text(script)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-qm", "base")
    sha = _git(repo, "rev-parse", "HEAD")
    return repo, sha, _args(tmp_path, sha, reps, timeout)


def _args(tmp_path: Path, sha: str, reps: int, timeout: int) -> list[str]:
    args = shlex.split(bench_command(sha, reps, timeout, indexer=True))
    args[-4] = args[-4].replace("/tmp/reference-", f"{tmp_path}/reference-")
    return args


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 10
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.02)


def test_indexer_guest_uses_current_source_and_separate_cache(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    value = repo / "verifier/src/value"
    fast = tmp_path / f"reference-build-{sha}"
    fast.mkdir()
    (fast / "fv").write_text("untouched")
    for n, hit in ((3, 0), (2, 1), (1, 0)):
        value.write_text(str(n))
        output = subprocess.check_output(args, cwd=repo, text=True, timeout=5)
        assert "median_s 8.0" in output and f"median_s {2 * n}.0" in output
        assert f"baseline_cached {hit}" in output and "Advisory" in output
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        assert builds.read_text().splitlines() == (["4", "3", "2"] if hit else ["4", str(n)])
        if hit:
            (tmp_path / f"reference-index-v1-{sha}/verifier").write_text("corrupt")
    assert (fast / "fv").read_text() == "untouched"
    assert _git(repo, "status", "--porcelain") == "M verifier/src/value"


def test_overlapping_benches_never_publish_a_candidate_as_baseline(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    (repo / "verifier/src/value").write_text("3")
    (repo / "verifier/src/slow").touch()  # only the candidate build is slow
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


def test_lock_wait_is_bounded_and_released_on_sigterm(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    lock_file = tmp_path / f"reference-bench-lock-{os.getuid()}"
    held = os.open(lock_file, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        blocked = subprocess.run(
            _args(tmp_path, sha, 1, 8), cwd=repo, capture_output=True, text=True, timeout=10
        )
    finally:
        os.close(held)
    assert blocked.returncode == 1 and "bench deadline exceeded" in blocked.stderr
    assert "waiting for an earlier bench" in blocked.stderr
    assert not (tmp_path / f"reference-{sha}").exists()

    (repo / "verifier/src/slow").touch()
    proc = subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    _wait_for(tmp_path / "started")
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=10)
    assert proc.returncode != 0
    (repo / "verifier/src/slow").unlink()
    output = subprocess.check_output(args, cwd=repo, text=True, timeout=10)
    assert parse_reference_bench_output(output) == (8.0, 8.0)


def _ppid(pid: int) -> int:
    stat_text = Path(f"/proc/{pid}/stat").read_text()
    return int(stat_text.rpartition(")")[2].split()[1])


def _wait_pgid_gone(pgid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    with pytest.raises(ProcessLookupError):
        while time.monotonic() < deadline:
            os.killpg(pgid, 0)
            time.sleep(0.02)


def _kill_guest_mid_compile(
    tmp_path: Path, repo: Path, args: list[str], delay: str, *, reap: bool
) -> tuple[subprocess.Popen[bytes], int]:
    """SIGKILL the Python guest itself mid-compile."""
    slow = repo / "verifier/src/slow"
    slow.write_text(delay)
    guest = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_for(tmp_path / "started")
    compiler = int((tmp_path / "started").read_text())
    os.killpg(compiler, 0)
    guest.kill()
    if reap:
        guest.wait(timeout=10)
    slow.unlink()
    return guest, compiler


def _kill_group(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("delay", "reap"), [("2", True), ("2", False), ("120", True), ("120", False)]
)
def test_retry_after_sigkill_stops_the_orphaned_compiler(
    tmp_path: Path, delay: str, reap: bool
) -> None:
    repo, sha, args = _setup(tmp_path)
    guest, compiler = _kill_guest_mid_compile(tmp_path, repo, args, delay, reap=reap)
    killed_at = time.monotonic()
    try:
        _wait_pgid_gone(compiler)
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        assert builds.read_text() == "4\n"
        retry = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=40)
        assert retry.returncode == 0, retry.stderr
        assert parse_reference_bench_output(retry.stdout) == (8.0, 8.0)
        finished = builds.read_text()
        assert finished == "4\n4\n"
        if delay == "2":  # look again once the killed compiler would have written its output
            time.sleep(max(0.0, killed_at + 3 - time.monotonic()))
        assert builds.read_text() == finished
        _wait_pgid_gone(compiler)
    finally:
        _kill_group(compiler)
        guest.wait(timeout=10)
    assert not list(tmp_path.glob("reference-bench-run-*"))


def test_worker_sigkill_stops_compiler_via_subreaper(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    slow = repo / "verifier/src/slow"
    slow.write_text("120")
    guest = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    compiler = 0
    try:
        _wait_for(tmp_path / "started")
        compiler = int((tmp_path / "started").read_text())
        worker = _ppid(compiler)
        assert worker != guest.pid
        # Verify compiler inherited the bench lock fd, not worker's supervisor pipes.
        worker_pipes = {
            target
            for fd in os.listdir(f"/proc/{worker}/fd")
            if (target := os.readlink(f"/proc/{worker}/fd/{fd}")).startswith("pipe:")
        }
        assert len(worker_pipes) == 2
        open_targets: set[str] = set()
        for fd in os.listdir(f"/proc/{compiler}/fd"):
            if int(fd) > 2:
                with contextlib.suppress(FileNotFoundError):
                    open_targets.add(os.readlink(f"/proc/{compiler}/fd/{fd}"))
        assert str(tmp_path / f"reference-bench-lock-{os.getuid()}") in open_targets
        assert not (open_targets & worker_pipes)
        os.kill(worker, signal.SIGKILL)
        assert guest.wait(timeout=10) == 137
        _wait_pgid_gone(compiler)
        slow.unlink()
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        assert builds.read_text() == "4\n"
        retry = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=20)
        assert retry.returncode == 0, retry.stderr
        assert parse_reference_bench_output(retry.stdout) == (8.0, 8.0)
        assert builds.read_text() == "4\n4\n"
    finally:
        if compiler:
            _kill_group(compiler)
        if guest.poll() is None:
            guest.kill()
        guest.wait(timeout=10)
    assert not list(tmp_path.glob("reference-bench-run-*"))


def test_unkillable_orphan_blocks_a_retry_only_until_its_deadline(tmp_path: Path) -> None:
    repo, sha, args = _setup(tmp_path)
    slow = repo / "verifier/src/slow"
    slow.write_text("120")
    guest = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    compiler = 0
    try:
        _wait_for(tmp_path / "started")
        compiler = int((tmp_path / "started").read_text())
        worker = _ppid(compiler)
        # Freeze worker then kill both supervisor and worker so the compiler survives
        # holding only the inherited bench lock descriptor.
        os.kill(worker, signal.SIGSTOP)
        guest.kill()
        os.kill(worker, signal.SIGKILL)
        guest.wait(timeout=10)
        slow.unlink()
        os.killpg(compiler, 0)
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        before = builds.read_text()
        blocked = subprocess.run(
            _args(tmp_path, sha, 1, 8), cwd=repo, capture_output=True, text=True, timeout=15
        )
        os.killpg(compiler, 0)
    finally:
        if compiler:
            _kill_group(compiler)
        if guest.poll() is None:
            guest.kill()
            guest.wait(timeout=10)
    assert blocked.returncode == 1 and not blocked.stdout
    assert "deadline exceeded waiting for an earlier bench" in blocked.stderr
    assert "compiled and timed nothing" in blocked.stderr
    assert builds.read_text() == before
    output = subprocess.check_output(args, cwd=repo, text=True, timeout=20)
    assert parse_reference_bench_output(output) == (8.0, 8.0)


def test_waiting_bench_never_kills_a_live_bench(tmp_path: Path) -> None:
    repo, _, args = _setup(tmp_path)
    (repo / "verifier/src/slow").write_text("3")
    first = subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, text=True)
    _wait_for(tmp_path / "started")
    (repo / "verifier/src/slow").unlink()
    second = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=40)
    assert "waiting for an earlier bench" in second.stderr
    assert parse_reference_bench_output(first.communicate(timeout=20)[0]) == (8.0, 8.0)
    assert first.returncode == second.returncode == 0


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


def test_live_owner_with_unreadable_proc_stat_is_never_killed(tmp_path: Path) -> None:
    repo, _, args = _setup(tmp_path)
    (repo / "verifier/src/slow").write_text("2")
    first = subprocess.Popen(
        args[args.index("python3") :],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for(tmp_path / "started")
        compiler = int((tmp_path / "started").read_text())
        fake_proc = tmp_path / "fake-proc"
        fake_proc.mkdir()
        (fake_proc / str(compiler)).symlink_to(f"/proc/{compiler}")
        owner_dir = fake_proc / str(first.pid)
        owner_dir.mkdir()
        (owner_dir / "fd").symlink_to(f"/proc/{first.pid}/fd")
        (owner_dir / "fdinfo").symlink_to(f"/proc/{first.pid}/fdinfo")
        # A directory at stat makes Path.read_text() raise IsADirectoryError (OSError).
        (owner_dir / "stat").mkdir()
        (repo / "verifier/src/slow").unlink()
        restricted = [a.replace("/proc", str(fake_proc)) for a in args]
        second = subprocess.run(restricted, cwd=repo, capture_output=True, text=True, timeout=30)
        first_out, first_err = first.communicate(timeout=20)
    finally:
        if first.poll() is None:
            first.kill()
            first.wait(timeout=10)
    assert first.returncode == 0, first_err
    assert second.returncode == 0, second.stderr
    assert parse_reference_bench_output(first_out) == (8.0, 8.0)
    assert parse_reference_bench_output(second.stdout) == (8.0, 8.0)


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
        # The unrelated process holding a flock on tmp_path must still be alive.
        os.kill(unrelated_pid, 0)
        assert result.returncode == 0, result.stderr
        assert parse_reference_bench_output(result.stdout) == (8.0, 8.0)
    finally:
        _kill_group(unrelated_pid)


@pytest.mark.parametrize("kind", ["symlink", "dangling", "dir", "fifo"])
def test_dedicated_lock_file_rejects_symlinks_and_non_regular_files(
    tmp_path: Path, kind: str
) -> None:
    repo, _, args = _setup(tmp_path)
    lock_file = tmp_path / f"reference-bench-lock-{os.getuid()}"
    target = tmp_path / "outside-target"
    if kind == "symlink":
        target.write_text("untouched")
        lock_file.symlink_to(target)
    elif kind == "dangling":
        lock_file.symlink_to(target)
    elif kind == "fifo":
        os.mkfifo(lock_file, 0o600)
    else:
        lock_file.mkdir()
    result = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "unsafe bench lock" in result.stderr
    if kind == "symlink":
        assert target.read_text() == "untouched"
    elif kind == "dangling":
        assert not target.exists()
