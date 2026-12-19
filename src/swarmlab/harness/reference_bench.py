"""Construct an advisory FP2 benchmark executed only in the rollout guest."""

import re
import shlex

_GUEST = """
import json, os, pathlib, statistics, subprocess, sys
sha, count = sys.argv[1:]
base = pathlib.Path('/tmp/reference-' + sha)
if not base.exists():
    subprocess.run(['git', 'clone', '--local', '--no-checkout', '.', str(base)], check=True)
    subprocess.run(['git', 'checkout', '--detach', sha], cwd=base, check=True)
core = min(os.sched_getaffinity(0))
os.sched_setaffinity(0, {core})
cmd = ['python3', '-B', 'scripts/bench_fp2_verifier.py', '--profile', 'proved-fast',
       '--reps', '1', '--warmup', '0', '--json']
samples = {'baseline': [], 'current': []}
for i in range(int(count)):
    pair = [('baseline', base), ('current', pathlib.Path.cwd())]
    for label, root in (pair[::-1] if i % 2 else pair):
        out = subprocess.check_output(cmd, cwd=root, text=True)
        samples[label].append(json.loads(out)['verify_j1_wall_s'])
for label, values in samples.items():
    print(label, 'core', core, 'n', count, 'median_s', statistics.median(values),
          'spread_s', max(values) - min(values))
"""


def bench_command(sha: str, reps: object) -> str:
    if not re.fullmatch("[0-9a-f]{40}", sha) or type(reps) is not int or not 1 <= reps <= 31:
        raise ValueError("bench requires a pinned SHA and integer reps in 1..31")
    return shlex.join(["python3", "-c", _GUEST, sha, str(reps)])
