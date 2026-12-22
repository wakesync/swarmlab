#!/usr/bin/env python3
"""Check, inside ONE SPARE rollout guest, that the FP2 quick bench can run there.

1. On the host, from this repo, write the exact command the harness would send:

    uv run --locked python -B -c "from swarmlab.harness.reference_bench import bench_command as b; \
print(b('<FP2 base_sha>', 1, 900, indexer=True))" > bench.cmd

2. Copy this file and bench.cmd into the spare guest, for example to /tmp.
3. In the guest, as the user that runs agent commands, with no bench running:

    cd /work/repo && python3 -B /tmp/check_bench_guest.py --spare-guest /tmp/bench.cmd

Allow 15 minutes. It deletes /tmp/reference-* (bench caches) and kills benches it
started. Exit 0 and "ALL REQUIRED CHECKS PASSED" means go. Any FAIL means no go.
WARN on perf is fine: the quick bench does not use perf. Discard the guest after.
"""

from __future__ import annotations

import inspect
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

ENTRY = "\n_run_in_pid_namespace(run_bench)\n"
failures: list[str] = []


def report(name: str, ok: bool, detail: object = "", *, required: bool = True) -> None:
    print("PASS" if ok else "FAIL" if required else "WARN", name, detail, flush=True)
    if required and not ok:
        failures.append(name)


def probe() -> None:
    """Runs as the bench would: its source replaces the bench body in the real command."""
    import os
    import pathlib
    import signal
    import subprocess
    import sys
    import tempfile

    bad: list[str] = []

    def check(name: str, ok: bool, detail: object = "", required: bool = True) -> None:
        print("PASS" if ok else "FAIL" if required else "WARN", name, detail, flush=True)
        if required and not ok:
            bad.append(name)

    def run(name: str, *cmd: str, required: bool = True, cwd: str | None = None) -> None:
        try:
            done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120)
            tail = (done.stdout + done.stderr).strip()[-300:]
            check(name, done.returncode == 0, tail, required)
        except (OSError, subprocess.TimeoutExpired) as exc:
            check(name, False, exc, required)

    pids = [p for p in os.listdir("/proc") if p.isdigit()]
    private = os.readlink("/proc/self") == str(os.getpid()) and len(pids) < 10
    check("private proc", private, f"{len(pids)} processes visible")
    check("uid/gid mapping", 65534 not in (os.getuid(), os.getgid()), (os.getuid(), os.getgid()))

    child = subprocess.Popen(["sleep", "30"])
    fd = os.pidfd_open(child.pid)
    signal.pidfd_send_signal(fd, signal.SIGKILL)
    os.close(fd)
    check("pidfd open and signal", child.wait(timeout=5) == -signal.SIGKILL)

    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(before)})
    seen = subprocess.check_output(
        [sys.executable, "-c", "import os; print(os.sched_getaffinity(0))"], text=True
    )
    check("cpu affinity is inherited", seen.strip() == str({min(before)}), seen.strip())
    os.sched_setaffinity(0, before)

    run("git status", "git", "status", "--porcelain")
    run("perf access", "perf", "stat", "-e", "cycles", "true", required=False)
    with tempfile.TemporaryDirectory(prefix="bench-check-") as tmp:
        crate = pathlib.Path(tmp)
        (crate / "src").mkdir()
        # A library needs no system linker, which the bench does not need either.
        (crate / "src/lib.rs").write_text("pub fn f() {}\n")
        (crate / "Cargo.toml").write_text('[package]\nname = "p"\nversion = "0.1.0"\n')
        toolchain = pathlib.Path("rust-toolchain.toml")
        if toolchain.exists():
            (crate / toolchain).write_text(toolchain.read_text())
        for state in ("cold", "warm"):
            run(f"cargo build, {state}", "cargo", "build", "--offline", cwd=tmp)
    sys.exit(1 if bad else 0)


def processes() -> list[tuple[int, int, str, int]]:
    """Live ``(pid, parent, name, PID namespace depth)`` entries."""
    found: list[tuple[int, int, str, int]] = []
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue
        f = dict(line.split(":\t", 1) for line in lines if ":\t" in line)
        if f["State"][0] not in "ZX":
            depth = len(f["NSpid"].split())
            found.append((int(f["Pid"]), int(f["PPid"]), f["Name"], depth))
    return found


def nested() -> list[tuple[int, int, str, int]]:
    return [p for p in processes() if p[3] > 1]


def wait_until(ready: Callable[[], bool], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while not ready():
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


def clear_caches() -> None:
    for path in Path("/tmp").glob("reference-*"):
        subprocess.run(["chmod", "-R", "u+rwX", str(path)], check=False)
        shutil.rmtree(path)


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] != "--spare-guest":
        print(__doc__)
        return 2
    args = shlex.split(Path(sys.argv[2]).read_text())
    if args[0] != "timeout" or args[-4].count(ENTRY) != 1:
        print("bench.cmd does not match this script; regenerate it from the same commit")
        return 2
    if busy := nested():
        print("not a spare guest, nested PID namespaces are active:", busy)
        return 2
    git_status = ["git", "status", "--porcelain"]
    tree = subprocess.check_output(git_status)
    clear_caches()

    body = "\n" + inspect.getsource(probe) + "\n_run_in_pid_namespace(probe)\n"
    done = subprocess.run([*args[:-4], args[-4].replace(ENTRY, body), *args[-3:]], check=False)
    report("unshare and namespace probes", done.returncode == 0, f"exit {done.returncode}")
    if done.returncode:
        return 1

    # Timeout during a cold run: everything it started must be gone.
    short = subprocess.run([*args[:3], "5", *args[4:]], capture_output=True, check=False)
    report("timeout exit code", short.returncode in (124, 137), f"exit {short.returncode}")
    report("timeout leaves no process", wait_until(lambda: not nested(), 5), nested())

    # Kill the lock holder mid-compile, then start the next run at once. Nothing was
    # published yet, so that run is also the cold-cache one.
    clear_caches()
    first = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    report("compiler started", wait_until(lambda: any(p[2] == "rustc" for p in nested()), 120))
    live = processes()
    marked = {pid for pid, _, name, _ in live if name.startswith("refb-")}
    holders = [pid for pid, parent, _, depth in live if depth == 1 and {pid, parent} <= marked]
    report("lock holder found", len(holders) == 1, holders)
    for pid in holders:
        signal.pidfd_send_signal(os.pidfd_open(pid), signal.SIGKILL)

    for state, hit in (("cold", 0), ("warm", 1)):
        start = time.monotonic()
        done = subprocess.run(args, capture_output=True, text=True, check=False)
        ok = done.returncode == 0 and f"baseline_cached {hit} " in done.stdout
        tail = (done.stdout + done.stderr)[-600:]
        report(f"real bench, {state} cache", ok, f"{time.monotonic() - start:.0f}s\n{tail}")
    first.wait()
    report("no process left behind", wait_until(lambda: not nested(), 5), nested())

    ids = (os.getuid(), os.getgid())
    wrong = [
        str(path)
        for top in Path("/tmp").glob("reference-*")
        for path in (top, *top.rglob("*"))
        if (path.lstat().st_uid, path.lstat().st_gid) != ids
    ]
    report("cache files owned by this user", not wrong, wrong[:5])
    report("repo unchanged", subprocess.check_output(git_status) == tree)
    print("FAILED: " + ", ".join(failures) if failures else "ALL REQUIRED CHECKS PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
