"""Construct an advisory FP2 benchmark executed only in the rollout guest."""

import re
import shlex
from collections.abc import Mapping

# A nudge for common copy/pastes, not a shell parser or a security boundary.
# Never rewrite part of a command or pretend a skipped operation succeeded.
_FULL_BENCH = re.compile(
    r"(?:^|[;&|\n(])[ \t]*(?:time\s+)?(?:timeout\s+\d+s?\s+)?"
    r"(?:/usr/bin/)?python3?\s+(?:-B\s+)?(?:/work/repo/|\./)?"
    r"scripts/bench_fp2_verifier\.py\s+--profile(?:[=\s]|$)"
)


def default_reps(*, indexer: bool) -> int:
    """At least two, so paired samples alternate AB/BA and report a real spread."""
    return 2 if indexer else 3


def bench_guidance(*, indexer: bool, seeded: bool) -> str:
    text = (
        f"\nUse bench(reps={default_reps(indexer=indexer)}) after editing for advisory paired "
        "timings against the pinned base_sha. Skip the full bench_fp2_verifier.py driver: the "
        "independent Witness runs it after finish. bench checks only one honest stored case, not "
        "unit tests, same_simd, compile_circuit or altered-proof refusals. Targeted fast unit "
        "tests are fine for tricky edits. Call finish promptly."
    )
    if indexer:
        text += (
            " Indexer bench is single-core and advisory, with incremental opt-level=1 builds. "
            "Compare relative deltas, not absolute seconds or frontier scores."
        )
    if seeded:
        text += (
            " This workspace is seeded, but bench compares with base_sha, not the seeded "
            "incumbent. Bench once before editing and once after, then compare the two deltas "
            "to see your own gain."
        )
    return text


def requests_full_bench(arguments: Mapping[str, object]) -> bool:
    cmd = arguments.get("cmd", arguments.get("command"))
    return isinstance(cmd, str) and len(cmd) <= 60_000 and _FULL_BENCH.search(cmd) is not None


_GUEST = """
import ctypes, fcntl, hashlib, json, os, pathlib, runpy, shutil, signal, stat, statistics, subprocess, sys, tempfile, time

def terminate(signum, frame):
    raise SystemExit(124)

signal.signal(signal.SIGTERM, terminate)
seconds, sha, count = sys.argv[1:]
deadline = time.monotonic() + int(seconds)
base = pathlib.Path('/tmp/reference-' + sha)
RUN = 'reference-bench-run-'

def remaining():
    left = int(deadline - time.monotonic())
    if left < 1:
        sys.exit('bench deadline exceeded')
    return left

def make_writable(path, contents=False):
    # Directories only by default: checkouts can hard-link their git objects.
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
                if contents and not entry.is_symlink():
                    try:
                        entry.chmod(0o600)
                    except OSError:
                        pass

def move_aside(path, folder):
    # Moving a directory to a new parent needs write permission on it. A symlink
    # is renamed itself, its target is never touched.
    if os.path.lexists(path):
        make_writable(path)
        path.rename(folder / path.name)

# One bench at a time: runs share the checkout, source path, caches and CPU, and
# an earlier bench can outlive its transport timeout. Lock a dedicated bench-only
# regular file (never the shared parent directory, never following symlinks, and
# owned by our UID). Every child inherits the lock descriptor so exclusion holds
# even if both supervisor and worker die. A small supervisor/worker pair tears
# down child process groups on SIGKILL without scanning /proc or signalling any
# process outside this bench's own children.
uid = os.getuid()
lock_path = base.with_name(f'reference-bench-lock-{uid}')

def open_lock():
    flags = os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        sys.exit(f'unsafe bench lock file: {exc}')
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != uid:
            sys.exit('unsafe bench lock file')
    except BaseException:
        os.close(fd)
        raise
    return fd, (st.st_dev, st.st_ino)

def acquire_lock():
    waited = False
    while True:
        fd, ident = open_lock()
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if deadline - time.monotonic() < 1:
                        sys.exit('bench deadline exceeded waiting for an earlier bench to exit; '
                                 'this bench compiled and timed nothing')
                    if not waited:
                        print('waiting for an earlier bench to exit', file=sys.stderr, flush=True)
                        waited = True
                    time.sleep(0.1)
            try:
                cur = os.lstat(lock_path)
            except OSError:
                cur = None
            if (
                cur is not None
                and stat.S_ISREG(cur.st_mode)
                and cur.st_uid == uid
                and (cur.st_dev, cur.st_ino) == ident
            ):
                return fd
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        if deadline - time.monotonic() < 1:
            sys.exit('bench deadline exceeded waiting for an earlier bench to exit; '
                     'this bench compiled and timed nothing')

_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36

def _prctl(option, arg):
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.prctl
    fn.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    fn.restype = ctypes.c_int
    return fn(option, arg, 0, 0, 0)

def _kill_and_reap(pgids, worker_pid=None):
    status = None
    # Every pgid in pgids is an unreaped child (either of worker, or reparented to
    # outer via PR_SET_CHILD_SUBREAPER), so its PID cannot be reused until we reap it.
    # Send all SIGKILLs strictly BEFORE reaping any member of pgids.
    for pgid in list(pgids):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if worker_pid is not None:
        while True:
            try:
                _, status = os.waitpid(worker_pid, 0)
                break
            except InterruptedError:
                continue
            except ChildProcessError:
                break
    if pgids:
        end = time.monotonic() + 5.0
        for pgid in list(pgids):
            while time.monotonic() < end:
                try:
                    info = os.waitid(os.P_PID, pgid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
                except ChildProcessError:
                    break
                if info is not None:
                    break
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    break
                time.sleep(0.01)
            # Final kill while pgid is still pinned (unreaped), then reap.
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    end = time.monotonic() + 5.0
    while time.monotonic() < end:
        reaped = False
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return status
            if pid == 0:
                break
            reaped = True
        if not reaped:
            time.sleep(0.01)
    return status

lock = acquire_lock()
outer_pid = os.getpid()
_prctl(_PR_SET_CHILD_SUBREAPER, 1)
pg_r, pg_w = os.pipe()
ack_r, ack_w = os.pipe()
term_pending = False
worker_ready = False
worker_pid = 0

def on_outer_term(signum, frame):
    global term_pending
    term_pending = True
    if worker_ready and worker_pid:
        try:
            os.kill(worker_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

signal.signal(signal.SIGTERM, on_outer_term)
sys.stdout.flush()
sys.stderr.flush()
worker_pid = os.fork()

if worker_pid:
    os.close(pg_w)
    os.close(ack_r)
    tracked = set()
    try:
        while True:
            try:
                ready = os.read(pg_r, 1)
                break
            except InterruptedError:
                continue
        if ready:
            worker_ready = True
            if term_pending:
                try:
                    os.kill(worker_pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        buf = b''
        while ready:
            try:
                chunk = os.read(pg_r, 4096)
            except InterruptedError:
                continue
            if not chunk:
                break
            buf += chunk
            while b'\\n' in buf:
                line, buf = buf.split(b'\\n', 1)
                if len(line) > 1:
                    op, val = line[:1], int(line[1:])
                    if op == b'+':
                        tracked.add(val)
                    elif op == b'-':
                        tracked.discard(val)
                try:
                    os.write(ack_w, b'1')
                except OSError:
                    break
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.close(pg_r)
        os.close(ack_w)
        status = _kill_and_reap(tracked, worker_pid)
        os.close(lock)
    if status is None:
        os._exit(1)
    if os.WIFEXITED(status):
        os._exit(os.WEXITSTATUS(status))
    if os.WIFSIGNALED(status):
        os._exit(128 + os.WTERMSIG(status))
    os._exit(1)

os.close(pg_r)
os.close(ack_w)

def worker_terminate(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(124)

signal.signal(signal.SIGTERM, worker_terminate)
try:
    os.setpgid(0, 0)
except OSError:
    pass
_prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
if os.getppid() != outer_pid:
    os._exit(124)
os.write(pg_w, b'R')

active_pgids = set()

def _notify_outer(msg):
    try:
        os.write(pg_w, msg)
        os.read(ack_r, 1)
    except OSError:
        pass

class LockedPopen(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        self._pgid = None
        kwargs['pass_fds'] = tuple(dict.fromkeys((lock, *kwargs.get('pass_fds', ()))))
        if not kwargs.get('start_new_session') and kwargs.get('process_group') is None:
            kwargs['start_new_session'] = True
        own_group = bool(kwargs.get('start_new_session')) or kwargs.get('process_group') == 0
        super().__init__(*args, **kwargs)
        if own_group:
            self._pgid = self.pid
            active_pgids.add(self.pid)
            _notify_outer(f'+{self.pid}\\n'.encode())

    def _release_pgid(self):
        pgid = self._pgid
        if pgid is None:
            return
        self._pgid = None
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        active_pgids.discard(pgid)
        _notify_outer(f'-{pgid}\\n'.encode())

    def _peek_exited(self, flags):
        try:
            return os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOWAIT | flags) is not None
        except ChildProcessError:
            return True

    def wait(self, timeout=None):
        if self.returncode is None and self._pgid is not None:
            if timeout is None:
                if self._peek_exited(0):
                    self._release_pgid()
            else:
                end = time.monotonic() + timeout
                while not self._peek_exited(os.WNOHANG):
                    if time.monotonic() >= end:
                        raise subprocess.TimeoutExpired(self.args, timeout)
                    time.sleep(0.01)
                self._release_pgid()
        return super().wait(timeout=timeout)

    def poll(self):
        if self.returncode is None and self._pgid is not None:
            if self._peek_exited(os.WNOHANG):
                self._release_pgid()
            else:
                return None
        return super().poll()

# The pinned Runner and subprocess.run both look Popen up on the module.
subprocess.Popen = LockedPopen

def run_bench():
    # Every live run holds the lock, so any run directory visible here was abandoned.
    for left in base.parent.glob(RUN + '*'):
        make_writable(left)
        try:
            left.unlink() if left.is_symlink() or not left.is_dir() else shutil.rmtree(left)
        except OSError:
            pass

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
        with tempfile.TemporaryDirectory(dir=base.parent, prefix=RUN) as staging:
            fresh = pathlib.Path(staging) / 'checkout'
            subprocess.run(['git', 'clone', '--local', '--no-checkout', '.', fresh], check=True)
            subprocess.run(['git', '-C', fresh, 'checkout', '--detach', sha], check=True)
            if not pinned(fresh):
                sys.exit('wrong reference HEAD')
            move_aside(base, pathlib.Path(staging))
            fresh.rename(base)

    # Reuse the pinned verifier's staging, fixture and honest-proof checks.
    # This advisory sample is not a replacement for the independent Witness;
    # /tmp/reference-build-<sha> is an advisory same-UID rollout cache only.
    fp = runpy.run_path(str(base / 'scripts/bench_fp2_verifier.py'))
    core = min(os.sched_getaffinity(0))

    # Profile-specific keys: never run an fv artifact for indexer, even on the same SHA.
    artifact = 'verifier' if index else 'fv'
    cache = base.with_name(('reference-index-v1-' if index else 'reference-build-') + sha)
    incremental = base.with_name('reference-incremental-v1-' + sha)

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

    def manifest(folder):
        fixture = folder / 'fixture'
        if fixture.is_symlink() or not fixture.is_dir():
            raise ValueError('invalid fixture')
        binary = regular(folder / artifact)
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
        with tempfile.TemporaryDirectory(dir=cache.parent, prefix=RUN) as tmp:
            fresh = pathlib.Path(tmp) / 'build'
            fresh.mkdir(mode=0o700)
            shutil.copy(binary, fresh / artifact)
            shutil.copytree(fixture, fresh / 'fixture', symlinks=True)
            (fresh / 'manifest.json').write_text(json.dumps(manifest(fresh)))
            move_aside(cache, pathlib.Path(tmp))
            fresh.rename(cache)

    def index_build(root, scratch, budget):
        # Keep the pinned compiler, target detection and overflow checks, but use
        # a cheaper optimization profile for BOTH samples. Only the private staged
        # copy gets an extra script. Never feed rollout artifacts to the Witness.
        script = (root / 'build.sh').read_text()
        if script.count('opt-level=3') != 1 or script.count('codegen-units=1 ') != 1:
            sys.exit('unsupported indexer build profile')
        # Randomized source paths invalidate rustc's incremental state. Use one
        # stable path while compiling, never overlay or trust its previous contents.
        # Seed the candidate cache from a fresh baseline, never the reverse.
        stable = base.with_name('reference-source-' + sha)
        with tempfile.TemporaryDirectory(dir=base.parent, prefix=RUN) as tmp:
            stale = pathlib.Path(tmp)
            move_aside(stable, stale)
            if scratch.name == 'baseline' or incremental.is_symlink() or not incremental.is_dir():
                move_aside(incremental, stale)
            incremental.mkdir(mode=0o700, exist_ok=True)
            make_writable(incremental, contents=True)
            # The stock script also changes rustc's -o path on every invocation.
            script = script.replace('$out.$$', '$out.advisory')
            script = script.replace('opt-level=3', 'opt-level=1').replace(
                'codegen-units=1 ', 'codegen-units=16 -C incremental=' + str(incremental) + ' ')
            (root / 'advisory.sh').write_text(script)
            root.rename(stable)
            try:
                compiler = fp['Runner'](remaining(), scratch, stable)
                compiler.run(['sh', 'advisory.sh', 'verifier'], budget=budget)
            finally:
                stable.rename(root)

    def stage(tree, scratch, compile_native):
        remaining()
        scratch.mkdir()
        root = scratch / 'source'
        fp['frozen'](tree, index, root)
        runner = fp['Runner'](remaining(), scratch, root)
        if compile_native:
            budget = min(600, remaining(), max(1, int(seconds) * 2 // 5))
            if index:
                index_build(root, scratch, budget)
            else:
                runner.run(['sh', 'proved/build.sh', 'native'], budget=budget)
        return runner.run, root

    def sample(run, cmd):
        total = 0.0
        for _ in range(fp['INDEX_BATCH' if index else 'FV_BATCH']):
            remaining()
            args = (run, cmd, [core])
            total += (fp['honest'](*args, index=True) if index else fp['honest'](*args))[1]
        return total

    samples = {'baseline': [], 'current': []}
    with tempfile.TemporaryDirectory(prefix=RUN, dir=base.parent) as tmp:
        scratch = pathlib.Path(tmp)
        restored = restore_cache(scratch / 'cache-copy')
        hit = restored is not None
        baseline, root = stage(base, scratch / 'baseline', not hit)
        if hit:
            base_fixture = restored / 'fixture'
            base_binary = restored / artifact
        else:
            prepared = fp['prepare'](scratch / 'baseline', root)
            base_fixture = prepared
            base_binary = None
            # Verifiers without a file-backed fixture remain uncached.
            if prepared is not None:
                try:
                    publish(root / fp['V' if index else 'FV'], prepared)
                except (OSError, ValueError):
                    pass
        # Keep baseline and candidate fixtures isolated in private scratch so
        # untrusted candidate code cannot mutate baseline inputs mid-sampling.
        if base_fixture is not None:
            cand_fixture = scratch / 'current-fixture'
            shutil.copytree(base_fixture, cand_fixture, symlinks=True)
        else:
            cand_fixture = None
        cmd = fp['commands'](base_fixture, root)[int(index)]
        if base_binary is not None:
            cmd[0] = base_binary
        current, candidate = stage(pathlib.Path.cwd(), scratch / 'current', True)
        candidate_cmd = fp['commands'](cand_fixture, candidate)[int(index)]
        builds = {'baseline': (baseline, cmd), 'current': (current, candidate_cmd)}
        os.sched_setaffinity(0, {core})
        for i in range(int(count)):
            for label in (reversed(builds) if i % 2 else builds):
                samples[label].append(sample(*builds[label]))
    medians = {label: statistics.median(values) for label, values in samples.items()}
    for label, values in samples.items():
        print(label, 'core', core, 'n', count, 'median_s', medians[label],
              'spread_s', max(values) - min(values) if len(values) > 1 else 'n/a')
    base_med = medians['baseline']
    delta = (medians['current'] - base_med) / base_med * 100.0 if base_med > 0 else float('nan')
    print('summary delta_pct', delta, 'baseline_cached', int(hit), 'fixture_cached', int(hit))
    if index:
        print('Advisory single-core opt-level=1 only. Compare paired deltas, not Witness seconds or scores.')

try:
    run_bench()
finally:
    _kill_and_reap(active_pgids)
    for fd in (pg_w, ack_r, lock):
        try:
            os.close(fd)
        except OSError:
            pass
"""


def bench_command(sha: str, reps: object, timeout_s: int, *, indexer: bool = False) -> str:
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
            ("index = True\n" if indexer else "index = False\n") + _GUEST,
            str(seconds - 2),
            sha,
            str(reps),
        ]
    )
