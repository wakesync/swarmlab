"""Construct an advisory FP2 benchmark executed only in the rollout guest."""

import re
import shlex
from collections.abc import Mapping

from swarmlab.harness._bounded import GUEST_IO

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


_GUEST = (
    GUEST_IO
    + """
import ctypes, errno, hashlib, json, os, pathlib, runpy, select, shutil, signal, socket, statistics, subprocess, sys, tempfile, time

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
        for entry in entries(path, True):
            if entry.is_symlink(): continue
            try:
                if entry.is_dir(): entry.chmod(0o700)
                elif contents: entry.chmod(0o600)
            except OSError:
                pass

def move_aside(path, folder):
    # Moving a directory to a new parent needs write permission on it. A symlink
    # is renamed itself, its target is never touched.
    if os.path.lexists(path):
        try:
            make_writable(path)
        except (OSError, ValueError):
            pass
        path.rename(folder / path.name)

# One bench at a time: runs share the checkout, source path, caches and CPU, and
# an earlier bench can outlive its transport timeout.
# - Exclusion: bind a Linux abstract-namespace Unix socket keyed by UID and
#   canonical cache root; it cannot be renamed or deleted from the filesystem.
# - Containment: run the bench inside its own PID namespace so the kernel's
#   zap_pid_ns_processes() kills every descendant (including detached setsid /
#   close_fds=True grandchildren) when PID 1 exits.
# - Teardown order: a detached holder process owns the abstract socket and the
#   PID-namespace init child, releasing the socket strictly after waitpid(init)
#   proves the namespace is empty.
# - Admission: a killed holder drops the socket before its namespace is drained, so
#   the next owner also waits for that namespace's init (see earlier_init_alive).
_LIBC = ctypes.CDLL(None, use_errno=True)
_PR_SET_PDEATHSIG = 1
_CLONE_NEWNS = 0x00020000
_CLONE_NEWUSER = 0x10000000
_CLONE_NEWPID = 0x20000000
_MS_NOSUID = 2
_MS_NODEV = 4
_MS_NOEXEC = 8
_MS_REC = 0x4000
_MS_PRIVATE = 0x40000

_prctl_fn = _LIBC.prctl
_prctl_fn.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
_prctl_fn.restype = ctypes.c_int

_unshare_fn = _LIBC.unshare
_unshare_fn.argtypes = [ctypes.c_int]
_unshare_fn.restype = ctypes.c_int

_mount_fn = _LIBC.mount
_mount_fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_void_p]
_mount_fn.restype = ctypes.c_int

uid = os.getuid()
gid = os.getgid()
scope = hashlib.sha256(os.path.realpath(base.parent).encode('utf-8', 'surrogateescape')).hexdigest()[:24]
lock_addr = bytes([0]) + f'swarmlab-ref-bench-{uid}-{scope}'.encode('ascii')
# Process name (15 byte limit) shared by every run that contends for this lock.
MARK = b'refb-' + hashlib.sha256(lock_addr).hexdigest()[:10].encode('ascii')
PROC = '/proc'
# Only tests rewrite this line, for hosts whose AppArmor policy blocks id maps.
ALLOW_UNMAPPED_IDS = False

def proc_bytes(path):
    # procfs reports zero st_size even for populated pseudo-files.
    fd = os.open(path, os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size>4194304: raise OSError("invalid proc file")
        with os.fdopen(fd,"rb",closefd=False) as f:
            data = f.read(4194305)
        if len(data)>4194304: raise OSError("oversized proc file")
        return data
    finally:
        os.close(fd)

def processes():
    yield "self"
    with os.scandir(PROC) as it:
        for i, entry in enumerate(it):
            if i >= 65536: raise OSError("process scan limit")
            if entry.name.isdigit(): yield entry.name

def earlier_init_alive():
    # Call only while holding the lock. An earlier init was forked by a lock owner,
    # so it predates our bind, inherited MARK at fork, and never execs. The kernel
    # makes PID 1 a zombie only after every other process in its namespace is gone.
    # One pass is therefore enough: init is listed until then, whatever its
    # descendants fork, and no new one can appear. Nothing here is ever signalled.
    try:
        # hidepid can silently omit even our own processes: refuse, not guess.
        for mount in proc_bytes(pathlib.Path(PROC, 'self/mounts')).splitlines():
            if b' /proc proc ' in mount and b'hidepid=' in mount:
                raise OSError('/proc is mounted with hidepid')
        for pid in processes():
            try:
                raw = proc_bytes(pathlib.Path(PROC, pid, 'status'))
            except (FileNotFoundError, ProcessLookupError):
                if pid == 'self':
                    raise
                continue
            fields = dict(line.split(b':\\t', 1) for line in raw.splitlines() if b':\\t' in line)
            named = fields[b'Name'] == MARK
            nspid = fields[b'NSpid'].split()
            if pid == 'self':
                if not named:
                    raise OSError('process name was not applied')
                # Exactly one level below us: a bench inside a container is deeper.
                depth = len(nspid) + 1
            elif (named and len(nspid) == depth and nspid[-1] == b'1'
                  and fields[b'State'][:1] not in b'ZX'):
                return True
    except (OSError, KeyError) as exc:
        sys.exit(f'bench cannot check for earlier bench processes: {exc!r}; '
                 'this bench compiled and timed nothing')
    return False

def acquire_lock():
    waited = False
    sock = None
    while True:
        if sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_CLOEXEC)
            try:
                sock.bind(lock_addr)
                pathlib.Path('/proc/self/comm').write_bytes(MARK)
            except OSError as exc:
                sock.close()
                sock = None
                if exc.errno != errno.EADDRINUSE:
                    sys.exit(f'bench lock unavailable: {exc}')
        if sock is not None and not earlier_init_alive():
            return sock
        if deadline - time.monotonic() < 1:
            sys.exit('bench deadline exceeded waiting for '
                     + ('an earlier bench to exit; ' if sock is None else
                        'leftover processes of a killed earlier bench to exit; ')
                     + 'this bench compiled and timed nothing')
        if not waited:
            print('waiting for an earlier bench to exit', file=sys.stderr, flush=True)
            waited = True
        time.sleep(0.05)

def _write_id_map(path, content):
    fd = os.open(path, os.O_WRONLY)
    try:
        os.write(fd, content)
    finally:
        os.close(fd)

def _enter_pid_namespace():
    if uid == 0:
        if _unshare_fn(_CLONE_NEWNS | _CLONE_NEWPID) == 0:
            return True, None
        if _unshare_fn(_CLONE_NEWPID) == 0:
            return False, None
    has_mount_ns = False
    if _unshare_fn(_CLONE_NEWUSER | _CLONE_NEWNS | _CLONE_NEWPID) == 0:
        has_mount_ns = True
    elif _unshare_fn(_CLONE_NEWUSER | _CLONE_NEWPID) == 0:
        has_mount_ns = False
    else:
        err = ctypes.get_errno()
        return False, f'bench requires Linux PID namespace isolation (unshare failed: {os.strerror(err)})'
    try:
        _write_id_map('/proc/self/setgroups', b'deny')
    except OSError:
        pass
    try:
        _write_id_map('/proc/self/uid_map', f'{uid} {uid} 1\\n'.encode('ascii'))
        _write_id_map('/proc/self/gid_map', f'{gid} {gid} 1\\n'.encode('ascii'))
        problem = None if (os.getuid(), os.getgid()) == (uid, gid) else 'ids changed'
    except OSError as exc:
        problem = str(exc)
    if problem and not ALLOW_UNMAPPED_IDS:
        return False, (f'bench unavailable: could not verify the uid/gid mapping ({problem}). '
                       'Nothing was compiled or timed. This is a limit of this machine, '
                       'not a problem with your change.')
    return has_mount_ns, None

def _exit_code(status):
    if status is None:
        return 1
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return 1

def _wait_pid(pid):
    while True:
        try:
            _, status = os.waitpid(pid, 0)
            return status
        except InterruptedError:
            continue
        except ChildProcessError:
            return None

def _send_pidfd(pidfd, sig):
    try:
        signal.pidfd_send_signal(pidfd, sig)
    except OSError:
        pass

def _run_in_pid_namespace(target):
    sock = acquire_lock()
    outer_alive_r, outer_alive_w = os.pipe()
    term_r, term_w = os.pipe()
    status_r, status_w = os.pipe()
    os.set_blocking(term_w, False)
    term_pending = False
    term_ready = False

    def on_outer_term(signum, frame):
        nonlocal term_pending
        term_pending = True
        if term_ready:
            try:
                os.write(term_w, b'T')
            except OSError:
                pass

    signal.signal(signal.SIGTERM, on_outer_term)
    if term_pending:
        sock.close()
        for fd in (outer_alive_r, outer_alive_w, term_r, term_w, status_r, status_w):
            os.close(fd)
        sys.exit(124)

    sys.stdout.flush()
    sys.stderr.flush()
    holder_pid = os.fork()

    if holder_pid:
        sock.close()
        os.close(outer_alive_r)
        os.close(term_r)
        os.close(status_w)
        term_ready = True
        if term_pending:
            try:
                os.write(term_w, b'T')
            except OSError:
                pass
        chunks = []
        while True:
            try:
                chunk = os.read(status_r, 4096)
            except InterruptedError:
                continue
            except OSError:
                break
            if not chunk:
                break
            chunks.append(chunk)
        os.close(status_r)
        os.close(term_w)
        os.close(outer_alive_w)
        h_status = _wait_pid(holder_pid)
        msg = b''.join(chunks)
        if msg.startswith(b'E'):
            sys.exit(msg[1:].decode('utf-8', 'replace'))
        if msg.startswith(b'X'):
            os._exit(int(msg[1:].strip()))
        os._exit(_exit_code(h_status))

    # Holder process: own session so timeout/group SIGKILL of outer leaves it
    # alive to SIGKILL init, reap init (after zap_pid_ns_processes drains the
    # namespace), and only then close the abstract lock socket.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    os.close(outer_alive_w)
    os.close(term_w)
    os.close(status_r)
    os.setsid()

    if select.select([outer_alive_r], [], [], 0)[0]:
        sock.close()
        os._exit(0)

    has_mount_ns, ns_err = _enter_pid_namespace()
    if ns_err is not None:
        sock.close()
        try:
            os.write(status_w, b'E' + ns_err.encode('utf-8'))
        except OSError:
            pass
        os._exit(1)

    h_alive_r, h_alive_w = os.pipe()
    init_ready_r, init_ready_w = os.pipe()
    try:
        init_pid = os.fork()
    except OSError as exc:
        sock.close()
        try:
            os.write(status_w, b'E' + f'failed to start PID namespace init: {exc}'.encode('utf-8'))
        except OSError:
            pass
        os._exit(1)

    if init_pid:
        os.close(h_alive_r)
        os.close(init_ready_w)
        devnull = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(devnull, fd)
        if devnull > 2:
            os.close(devnull)
        try:
            init_pidfd = os.pidfd_open(init_pid)
        except OSError as exc:
            _wait_pid(init_pid)
            sock.close()
            try:
                os.write(status_w, b'E' + f'pidfd_open failed: {exc}'.encode('utf-8'))
            except OSError:
                pass
            os._exit(1)

        init_ready = False
        term_queued = False
        watch_term = True
        watch_ready = True
        while True:
            watch = [outer_alive_r, init_pidfd]
            if watch_term:
                watch.append(term_r)
            if watch_ready:
                watch.append(init_ready_r)
            try:
                ready, _, _ = select.select(watch, [], [])
            except InterruptedError:
                continue
            if outer_alive_r in ready:
                _send_pidfd(init_pidfd, signal.SIGKILL)
                break
            if init_pidfd in ready:
                break
            if init_ready_r in ready:
                try:
                    data = os.read(init_ready_r, 16)
                except OSError:
                    data = b''
                watch_ready = False
                os.close(init_ready_r)
                init_ready = bool(data)
                if init_ready and term_queued:
                    term_queued = False
                    _send_pidfd(init_pidfd, signal.SIGTERM)
            if term_r in ready:
                try:
                    data = os.read(term_r, 64)
                except OSError:
                    data = b''
                if not data:
                    watch_term = False
                elif init_ready:
                    _send_pidfd(init_pidfd, signal.SIGTERM)
                else:
                    term_queued = True

        if watch_ready:
            os.close(init_ready_r)
        status = _wait_pid(init_pid)
        os.close(init_pidfd)
        os.close(h_alive_w)
        os.close(outer_alive_r)
        os.close(term_r)
        sock.close()
        code = _exit_code(status)
        try:
            os.write(status_w, f'X{code}\\n'.encode('ascii'))
        except OSError:
            pass
        os.close(status_w)
        os._exit(0)

    # PID 1 of the bench PID namespace: arm PDEATHSIG=SIGKILL and verify the
    # holder pipe is still open (exit_files precedes exit_notify in do_exit, so
    # this closes the post-fork race window with no execve/credential changes).
    sock.close()
    os.close(outer_alive_r)
    os.close(term_r)
    os.close(status_w)
    os.close(h_alive_w)
    os.close(init_ready_r)

    if os.getpid() != 1:
        os._exit(1)
    if _prctl_fn(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        os._exit(1)
    if select.select([h_alive_r], [], [], 0)[0]:
        os._exit(137)
    os.close(h_alive_r)

    if has_mount_ns:
        if _mount_fn(None, b'/', None, _MS_REC | _MS_PRIVATE, None) == 0:
            if _mount_fn(b'proc', b'/proc', b'proc', _MS_NOSUID | _MS_NOEXEC | _MS_NODEV, None) != 0:
                _mount_fn(b'proc', b'/proc', b'proc', 0, None)

    bench_pidfd = -1
    term_in_init = False

    def on_init_term(signum, frame):
        nonlocal term_in_init
        term_in_init = True
        if bench_pidfd >= 0:
            _send_pidfd(bench_pidfd, signal.SIGTERM)

    signal.signal(signal.SIGTERM, on_init_term)
    bench_pid = os.fork()

    if bench_pid:
        os.close(init_ready_w)
        bench_pidfd = os.pidfd_open(bench_pid)
        if term_in_init:
            _send_pidfd(bench_pidfd, signal.SIGTERM)
        bench_status = None
        while True:
            try:
                pid, status = os.waitpid(-1, 0)
            except InterruptedError:
                continue
            except ChildProcessError:
                break
            if pid == bench_pid:
                bench_status = status
                break
        os.close(bench_pidfd)
        os._exit(_exit_code(bench_status))

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, terminate)
    os.write(init_ready_w, b'R')
    os.close(init_ready_w)
    target()
    sys.exit(0)

def entries(root, recursive=False):
    pending = [(root, 0)]
    remaining = 16384
    while pending:
        folder, depth = pending.pop()
        if depth > 32: raise ValueError("directory nesting limit")
        with os.scandir(folder) as it:
            for entry in it:
                remaining -= 1
                if remaining < 0: raise ValueError("directory entry limit")
                path = pathlib.Path(entry.path)
                if recursive and entry.is_dir(follow_symlinks=False):
                    pending.append((path, depth+1))
                yield path

def copy_tree(source, dest):
    if source.is_symlink() or not source.is_dir(): raise ValueError("invalid cache root")
    dest.mkdir(mode=0o700)
    remaining = 4 << 30
    for path in entries(source, True):
        target = dest / path.relative_to(source)
        if path.is_symlink(): raise ValueError("cache symlink")
        if path.is_dir():
            target.mkdir(mode=0o700)
            continue
        fd = os.open(path, os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            remaining -= info.st_size
            if not stat.S_ISREG(info.st_mode) or remaining < 0: raise ValueError("invalid cache file")
            with os.fdopen(fd,"rb",closefd=False) as src, target.open("xb") as dst:
                for _ in range(info.st_size // 65536 + 1):
                    chunk = src.read(65536)
                    if not chunk: break
                    dst.write(chunk)
                if dst.tell()!=info.st_size: raise ValueError("cache changed")
                os.fchmod(dst.fileno(), info.st_mode & 0o755)
        finally:
            os.close(fd)

def sweep_abandoned():
    with os.scandir(base.parent) as siblings:
        for entry in siblings:
            if not entry.name.startswith(RUN): continue
            left = pathlib.Path(entry.path)
            try:
                make_writable(left)
                left.unlink() if left.is_symlink() or not left.is_dir() else shutil.rmtree(left)
            except (OSError, ValueError):
                continue

def run_bench():
    # Live runs hold the lock; only abandoned directories remain.
    sweep_abandoned()

    def pinned(path):
        if path.is_symlink() or not (path / '.git').is_dir():
            return False
        head = bounded_run(['git', '-C', path, 'rev-parse', 'HEAD'], timeout=remaining())
        if head.returncode or head.stdout.strip() != sha:
            return False
        status = bounded_run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=all'],
                             timeout=remaining())
        return status.returncode == 0 and not status.stdout

    if not pinned(base):
        with tempfile.TemporaryDirectory(dir=base.parent, prefix=RUN) as staging:
            fresh = pathlib.Path(staging) / 'checkout'
            bounded_run(['git', 'clone', '--local', '--no-checkout', '.', fresh], check=True, timeout=remaining())
            bounded_run(['git', '-C', fresh, 'checkout', '--detach', sha], check=True, timeout=remaining())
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
        fd = os.open(path, os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 2<<30: raise ValueError("invalid artifact")
            with os.fdopen(fd,"rb",closefd=False) as stream:
                for _ in range(info.st_size//65536+1):
                    chunk = stream.read(65536)
                    if not chunk: break
                    digest.update(chunk)
                if stream.tell()!=info.st_size: raise ValueError("artifact changed")
        finally:
            os.close(fd)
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
        for path in entries(fixture, True):
            if path.is_symlink() or not path.is_dir():
                files.append(regular(path))
        hashes = {str(path.relative_to(folder)): sha256_file(path) for path in files}
        return {'sha': sha, 'files': hashes}

    def restore_cache(dest):
        # Copy-then-verify into private scratch so sampling never reads mutable /tmp cache directly.
        if cache.is_symlink() or not cache.is_dir():
            return None
        try:
            copy_tree(cache, dest)
            marker = regular(dest / 'manifest.json')
            if json.loads(read_file(marker),object_pairs_hook=unique,parse_constant=number,parse_float=number) != manifest(dest):
                return None
            return dest
        except (OSError, ValueError, RecursionError):
            return None

    def publish(binary, fixture):
        with tempfile.TemporaryDirectory(dir=cache.parent, prefix=RUN) as tmp:
            fresh = pathlib.Path(tmp) / 'build'
            fresh.mkdir(mode=0o700)
            shutil.copy(binary, fresh / artifact)
            copy_tree(fixture, fresh / 'fixture')
            write_file(fresh / 'manifest.json', json.dumps(manifest(fresh)))
            move_aside(cache, pathlib.Path(tmp))
            fresh.rename(cache)

    def index_build(root, scratch, budget):
        # Keep the pinned compiler, target detection and overflow checks, but use
        # a cheaper optimization profile for BOTH samples. Only the private staged
        # copy gets an extra script. Never feed rollout artifacts to the Witness.
        script = read_file(root / 'build.sh')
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
            write_file(root / 'advisory.sh', script)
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
            copy_tree(base_fixture, cand_fixture)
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

_run_in_pid_namespace(run_bench)
"""
)


def bench_command(sha: str, reps: object, timeout_s: int, *, indexer: bool = False) -> str:
    if type(timeout_s) is not int or not 1 <= timeout_s <= 86400 or type(indexer) is not bool:
        raise ValueError("invalid bench limits")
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
