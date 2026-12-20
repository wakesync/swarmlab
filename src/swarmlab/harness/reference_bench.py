"""Construct an advisory FP2 benchmark executed only in the rollout guest."""

import re
import shlex

_GUEST = """
import hashlib, json, os, pathlib, runpy, shutil, signal, statistics, subprocess, sys, tempfile, time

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
# This advisory sample is not a replacement for the independent Witness;
# /tmp/reference-build-<sha> is an advisory same-UID rollout cache only.
fp = runpy.run_path(str(base / 'scripts/bench_fp2_verifier.py'))
core = min(os.sched_getaffinity(0))

cache = base.with_name('reference-build-' + sha)

def remaining():
    left = int(deadline - time.monotonic())
    if left < 1:
        sys.exit('bench deadline exceeded')
    return left

def regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('invalid cache file')
    return path

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()

def make_writable(path):
    if path.is_symlink():
        return
    if path.is_dir():
        try:
            path.chmod(0o700)
        except OSError:
            pass
        for root_dir, dirs, files in os.walk(path):
            root_path = pathlib.Path(root_dir)
            for name in dirs:
                entry = root_path / name
                if not entry.is_symlink():
                    try:
                        entry.chmod(0o700)
                    except OSError:
                        pass
            for name in files:
                entry = root_path / name
                if not entry.is_symlink():
                    try:
                        entry.chmod(0o600)
                    except OSError:
                        pass
    else:
        try:
            path.chmod(0o600)
        except OSError:
            pass

def manifest(folder):
    fixture = folder / 'fixture'
    if fixture.is_symlink() or not fixture.is_dir():
        raise ValueError('invalid fixture')
    binary = regular(folder / 'fv')
    if not os.access(binary, os.X_OK):
        raise ValueError('invalid executable')
    regular(fixture / 'ids')
    files = [binary]
    for path in fixture.rglob('*'):
        if path.is_symlink() or not path.is_dir():
            files.append(regular(path))
    hashes = {str(path.relative_to(folder)): sha256_file(path) for path in files}
    return {'sha': sha, 'files': hashes}

def restore_cache(dest):
    # Copy-then-verify into private scratch so sampling never reads mutable /tmp cache directly.
    if cache.is_symlink() or not cache.is_dir():
        return None
    try:
        shutil.copytree(cache, dest, symlinks=True)
        marker = regular(dest / 'manifest.json')
        if json.loads(marker.read_text()) != manifest(dest):
            return None
        return dest
    except (OSError, ValueError, RecursionError):
        return None

def publish(binary, fixture):
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix='reference-bench-tmp-') as tmp:
        fresh = pathlib.Path(tmp) / 'build'
        fresh.mkdir(mode=0o700)
        shutil.copy(binary, fresh / 'fv')
        shutil.copytree(fixture, fresh / 'fixture', symlinks=True)
        (fresh / 'manifest.json').write_text(json.dumps(manifest(fresh)))
        stale = pathlib.Path(tmp) / 'stale'
        try:
            if os.path.lexists(cache):
                cache.rename(stale)
            fresh.rename(cache)
        finally:
            if os.path.lexists(stale):
                make_writable(stale)

def stage(tree, scratch, compile_native):
    remaining()
    scratch.mkdir()
    root = scratch / 'source'
    fp['frozen'](tree, False, root)
    runner = fp['Runner'](remaining(), scratch, root)
    if compile_native:
        budget = min(600, remaining(), max(1, int(seconds) * 2 // 5))
        runner.run(['sh', 'proved/build.sh', 'native'], budget=budget)
    return runner.run, root

def sample(run, cmd):
    total = 0.0
    for _ in range(fp['FV_BATCH']):
        remaining()
        total += fp['honest'](run, cmd, [core])[1]
    return total

samples = {'baseline': [], 'current': []}
with tempfile.TemporaryDirectory(prefix='reference-bench-run-') as tmp:
    scratch = pathlib.Path(tmp)
    restored = restore_cache(scratch / 'cache-copy')
    hit = restored is not None
    baseline, root = stage(base, scratch / 'baseline', not hit)
    if hit:
        base_fixture = restored / 'fixture'
        base_binary = restored / 'fv'
    else:
        prepared = fp['prepare'](scratch / 'baseline', root)
        base_fixture = prepared
        base_binary = None
        # Verifiers without a file-backed fixture remain uncached.
        if prepared is not None:
            try:
                publish(root / fp['FV'], prepared)
            except (OSError, ValueError):
                pass
    # Keep baseline and candidate fixtures isolated in private scratch so
    # untrusted candidate code cannot mutate baseline inputs mid-sampling.
    if base_fixture is not None:
        cand_fixture = scratch / 'current-fixture'
        shutil.copytree(base_fixture, cand_fixture, symlinks=True)
    else:
        cand_fixture = None
    cmd, _ = fp['commands'](base_fixture, root)
    if base_binary is not None:
        cmd[0] = base_binary
    current, candidate = stage(pathlib.Path.cwd(), scratch / 'current', True)
    candidate_cmd, _ = fp['commands'](cand_fixture, candidate)
    builds = {'baseline': (baseline, cmd), 'current': (current, candidate_cmd)}
    os.sched_setaffinity(0, {core})
    for i in range(int(count)):
        for label in (reversed(builds) if i % 2 else builds):
            samples[label].append(sample(*builds[label]))
medians = {label: statistics.median(values) for label, values in samples.items()}
for label, values in samples.items():
    print(label, 'core', core, 'n', count, 'median_s', medians[label],
          'spread_s', max(values) - min(values))
base_med = medians['baseline']
delta = (medians['current'] - base_med) / base_med * 100.0 if base_med > 0 else float('nan')
print('summary delta_pct', delta, 'baseline_cached', int(hit), 'fixture_cached', int(hit))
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
