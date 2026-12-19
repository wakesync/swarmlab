"""Construct an advisory FP2 benchmark executed only in the rollout guest."""

import re
import shlex

_GUEST = """
import os, pathlib, runpy, signal, statistics, subprocess, sys, tempfile, time

def terminate(signum, frame):
    raise SystemExit(124)

signal.signal(signal.SIGTERM, terminate)
seconds, sha, count = sys.argv[1:]
deadline = time.monotonic() + int(seconds)
base = pathlib.Path('/tmp/reference-' + sha)

def pinned(path):
    if path.is_symlink() or not (path / '.git').is_dir():
        return False
    head = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture_output=True, text=True)
    if head.returncode or head.stdout.strip() != sha:
        return False
    status = subprocess.run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=all'],
                            capture_output=True)
    return status.returncode == 0 and not status.stdout

if not pinned(base):
    with tempfile.TemporaryDirectory(dir=base.parent) as staging:
        fresh = pathlib.Path(staging) / 'checkout'
        subprocess.run(['git', 'clone', '--local', '--no-checkout', '.', fresh], check=True)
        subprocess.run(['git', '-C', fresh, 'checkout', '--detach', sha], check=True)
        if not pinned(fresh):
            sys.exit('wrong reference HEAD')
        if os.path.lexists(base):
            base.rename(pathlib.Path(staging) / 'stale')
        fresh.rename(base)

# Reuse the pinned verifier's staging, fixture and honest-proof checks.
# This advisory sample is not a replacement for the independent Witness.
fp = runpy.run_path(str(base / 'scripts/bench_fp2_verifier.py'))
core = min(os.sched_getaffinity(0))

def build(tree, scratch):
    scratch.mkdir()
    root = scratch / 'source'
    fp['frozen'](tree, False, root)
    remaining = int(deadline - time.monotonic())
    if remaining < 1:
        sys.exit('bench deadline exceeded')
    runner = fp['Runner'](remaining, scratch, root)
    runner.run(['sh', 'proved/build.sh', 'native'], budget=min(600, remaining, max(1, int(seconds) * 2 // 5)))
    fixture = fp['prepare'](scratch, root)
    cmd, _ = fp['commands'](fixture, root)
    return runner.run, cmd

def sample(run, cmd):
    return sum(fp['honest'](run, cmd, [core])[1] for _ in range(fp['FV_BATCH']))

samples = {'baseline': [], 'current': []}
with tempfile.TemporaryDirectory() as tmp:
    pair = [('baseline', base), ('current', pathlib.Path.cwd())]
    builds = {label: build(tree, pathlib.Path(tmp) / label) for label, tree in pair}
    os.sched_setaffinity(0, {core})
    for i in range(int(count)):
        for label, _ in (pair[::-1] if i % 2 else pair):
            samples[label].append(sample(*builds[label]))
for label, values in samples.items():
    print(label, 'core', core, 'n', count, 'median_s', statistics.median(values),
          'spread_s', max(values) - min(values))
"""


def bench_command(sha: str, reps: object, timeout_s: int) -> str:
    if not re.fullmatch("[0-9a-f]{40}", sha) or type(reps) is not int or not 1 <= reps <= 31:
        raise ValueError("bench requires a pinned SHA and integer reps in 1..31")
    # Runner owns separate sessions. Let its budgets expire first; TERM also
    # unwinds Runner cleanup during the one-second kill grace.
    # Reserve time for kill escalation and returning the receipt before worker expiry.
    seconds = timeout_s - min(30, max(3, timeout_s // 10))
    if seconds <= 2:
        raise ValueError("bench timeout too short for safe teardown")
    return shlex.join(
        [
            "timeout",
            "-k",
            "1",
            str(seconds),
            "python3",
            "-I",
            "-c",
            _GUEST,
            str(seconds - 2),
            sha,
            str(reps),
        ]
    )
