"""Replay train diffs in bubblewrap, or POST to a trusted Firecracker pack endpoint.

Worker protocol: POST {problem_id, attempt_id, diff}, return a VerificationReceipt.
Dev mode executes trusted fixtures only, without isolation, and cannot attest.

The performance packs are measured with their own repetitions and noise rule. The Rust pack
needs rustc, cc and prlimit in /usr/bin of the sandbox. Without them nothing is graded.

A row gets a receipt only for a conclusive result. If the verifier itself failed or timed out,
stderr names the row as NO GRADE and the other rows keep their receipts.
The algo worker cannot tell a failed process launch in its public tests from a wrong answer, so
that failure must repeat. Two failed launches in a row and then a good baseline still give FAIL.

Exit codes: 0 all rows graded, 1 receipts written but some rows have no grade, 2 refused,
nothing written.
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.hashing import compute_receipt_id, sha256_text
from swarmlab.contracts.ledger import receipt_id_matches_content
from swarmlab.contracts.models import SandboxKind, Verdict, VerificationReceipt
from swarmlab.mcp.witness import apply_patch_to_text
from swarmlab.rlvr.distill import read_rows, witness_binding, witness_messages_sha256

ROOT = Path(__file__).resolve().parents[1]
CPU = "cpu-perf-regression-v1"
OSS = "oss-ticket-pack-v1"
ALGO = "algo-opt-pack-v1"
RUST = "rust-perf-pack-v1"
# The guest name and the adapter files of each pack.
PACKS = {
    CPU: ("cpu", ("cpu_perf_regression.py",)),
    OSS: ("oss", ("oss_ticket_pack.py", "_ticket_child.py")),
    ALGO: ("algo", ("algo_opt_pack.py",)),
    RUST: ("rust", ("rust_perf_pack.py",)),
}
NO_TOOLCHAIN = 3
NO_GRADE = 4
# Killed by a signal: as Python reports it, and as bwrap and shells do.
KILLED = (*range(-64, 0), *range(129, 193))
_GUEST = """
import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
task, diff=json.load(sys.stdin)
if sys.argv[2]=='cpu':
    import cpu_perf_regression as cpu
    repo=cpu.materialize_task(task,Path('repo'))
    result=cpu.verify_candidate(repo,diff,expected_task_id=task)
    passed=result.verdict=='pass' and result.improved
else:
    import oss_ticket_pack as oss
    result=oss.verify_ticket_patch(task,diff)
    passed=bool(result)
if getattr(result,'infra_error',None): raise RuntimeError(result.infra_error)
print(json.dumps(passed))
"""
# A failure is a training label, so it needs a conclusive result of the submission and then a
# completed measurement of the pinned baseline. The second output line holds the measurements.
_PERF_GUEST = """
import sys,json,secrets,shutil
from pathlib import Path
sys.path.insert(0,sys.argv[1])
task, submission=json.load(sys.stdin)
if sys.argv[2]=='algo':
    import algo_opt_pack as pack
    target='target.py'
else:
    import rust_perf_pack as pack
    target='target.rs'
    if not all(map(shutil.which,('rustc','cc','/usr/bin/prlimit'))): sys.exit(3)
repo=pack.materialize_task(task,Path('repo'))
def verify(source,**options):
    # The seed is drawn after the submission is fixed.
    if target=='target.rs': options['seed']=secrets.randbelow(2**32-1)+1
    return pack.verify_candidate(repo,source,expected_task_id=task,**options)
result=verify(submission)
if result.verdict!='pass':
    if not result.conclusive:
        print('inconclusive result:',result.error or 'invalid timing',file=sys.stderr); sys.exit(4)
    # The algo worker reports a failed launch in its public tests like a wrong answer, without an
    # error. A wrong answer fails again. A refused source and the Rust pack have an error here.
    if target=='target.py' and not result.error and not result.public_passed:
        again=verify(submission,reps=1)
        if again.error or again.public_passed or not again.conclusive:
            print('the public failure did not repeat',file=sys.stderr); sys.exit(4)
    check=verify((repo/target).read_text(),reps=1)
    if check.verdict!='pass':
        print('the pinned baseline was not measured:',check.error,file=sys.stderr); sys.exit(4)
print(json.dumps(result.verdict=='pass' and result.improved))
metrics={} if result.speedup is None else {'speedup':result.speedup}
if target=='target.rs': metrics['seed']=result.seed
print(json.dumps(metrics))
"""


class MissingToolchain(ValueError):
    """The sandbox cannot compile Rust, so no submission was graded."""


class NoGrade(Exception):
    """The verifier failed on this row, which says nothing about the submission."""


def rust_source(task: str, diff: str) -> str:
    """Return the whole patched file, which is what the pack grades. Empty if it cannot apply."""
    base = (ROOT / "problems" / RUST / task / "target.rs").read_text()
    header = "diff --git a/target.rs b/target.rs\n"
    if diff.startswith(header):
        diff = diff.removeprefix(header)
        diff = re.sub(r"^index [0-9a-f]+\.\.[0-9a-f]+(?: 100644)?\n", "", diff)
    if not diff.startswith("--- a/target.rs\n+++ b/target.rs\n@@ "):
        return ""
    try:
        return apply_patch_to_text(base, diff)
    except (ValueError, IndexError):
        return ""


def remote(url: str, problem: str, attempt: str, diff: str) -> VerificationReceipt:
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host or parsed.username or parsed.fragment or parsed.query:
        raise ValueError("invalid worker endpoint")
    conn: http.client.HTTPConnection
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, parsed.port, timeout=120)
    elif parsed.scheme == "http" and host in ("127.0.0.1", "::1"):
        conn = http.client.HTTPConnection(host, parsed.port, timeout=120)
    else:
        raise ValueError("worker requires HTTPS or loopback")
    try:
        body = json.dumps(dict(problem_id=problem, attempt_id=attempt, diff=diff))
        conn.request("POST", parsed.path or "/", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("worker failed")
        r = VerificationReceipt.model_validate_json(response.read(1048576))
    finally:
        conn.close()
    if not (
        receipt_id_matches_content(r)
        and r.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
        and r.security_acceptance
        and r.allow_unsandboxed_reason is None
        and (r.problem_id, r.attempt_id, r.patch_sha256) == (problem, attempt, sha256_text(diff))
    ):
        raise ValueError("untrusted or mismatched worker receipt")
    if r.verdict in (Verdict.TIMEOUT, Verdict.ERROR):
        raise NoGrade(f"worker verdict: {r.verdict}")
    return r


def local(
    problem: str, attempt: str, diff: str, reason: str | None, digest: str | None = None
) -> VerificationReceipt:
    pack, _, task = problem.partition(":")
    adapters = ROOT / "src/swarmlab/adapters"
    name, modules = PACKS[pack]
    script = _GUEST if pack in (CPU, OSS) else _PERF_GUEST
    base = ROOT / "problems" / pack
    lock = sha256_text((base / "lock.json").read_text())
    cmd: list[str] = []
    guest = str(adapters)
    kind = SandboxKind.LOCAL_PROCESS
    if reason is None:
        kind = SandboxKind.BWRAP
        guest = "/app/src/swarmlab/adapters"
        cmd = [
            "/usr/bin/bwrap",
            "--die-with-parent",
            "--new-session",
            "--unshare-all",
            "--cap-drop",
            "ALL",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "--ro-bind",
            str(base),
            f"/app/problems/{pack}",
        ]
        for module in modules:
            cmd += ["--ro-bind", str(adapters / module), f"{guest}/{module}"]
        if pack == RUST:
            # Debian's /usr/bin/cc links through /etc/alternatives. Linkers read /proc/self.
            cmd += ["--ro-bind-try", "/etc/alternatives", "/etc/alternatives", "--proc", "/proc"]
    environment = hashlib.sha256((kind + lock + script).encode())
    for module in modules:
        environment.update(hashlib.sha256((adapters / module).read_bytes()).digest())
    cmd += ["/usr/bin/python3", "-IBS", "-c", script, guest, name]
    submission = rust_source(task, diff) if pack == RUST else diff
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp,
                env={"PATH": "/usr/bin:/bin"},
                input=json.dumps([task, submission]),
                text=True,
                capture_output=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            raise NoGrade("the sandbox timed out") from None
    if pack == RUST and proc.returncode == NO_TOOLCHAIN:
        raise MissingToolchain
    if proc.returncode in KILLED:
        raise NoGrade("the sandbox was killed")
    # _GUEST raises RuntimeError only for infra_error.
    infra = script is _GUEST and proc.returncode == 1 and "\nRuntimeError: " in proc.stderr
    if infra or (script is _PERF_GUEST and proc.returncode == NO_GRADE):
        raise NoGrade(proc.stderr.strip().rpartition("\n")[2][:500])
    proc.check_returncode()
    verdict, _, measured = proc.stdout.partition("\n")
    if verdict not in ("true", "false") or bool(measured) is not (script is _PERF_GUEST):
        raise ValueError("invalid pack result")
    passed = verdict == "true"
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        problem_id=problem,
        attempt_id=attempt,
        patch_sha256=sha256_text(diff),
        verdict=Verdict.PASS if passed else Verdict.FAIL,
        metric_value=float(passed),
        metrics=json.loads(measured) if measured else {},
        sandbox_kind=kind,
        security_acceptance=False,
        allow_unsandboxed_reason=reason,
        stdout_sha256=sha256_text(proc.stdout),
        stderr_sha256=sha256_text(proc.stderr),
        duration_seconds=time.monotonic() - start,
        environment_digest=environment.hexdigest(),
        metadata={"messages_sha256": digest} if digest else {},
        replayed_from_base_sha=lock,
        verified_at=datetime.now(UTC),
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--worker-url", help="VerificationReceipt JSON endpoint, not raw worker /v1/verify"
    )
    group.add_argument("--allow-local-dev-sandbox-reason")
    args = parser.parse_args()
    reason = args.allow_local_dev_sandbox_reason
    if reason is not None and not reason.strip():
        parser.error("nonempty dev reason required")
    results: list[str] = []
    ungraded = 0
    try:
        for row in read_rows(args.source):
            problem, attempt, _ = witness_binding(row)
            pack, _, task = problem.partition(":")
            diff = row["diff"]
            if pack not in PACKS or not task or not diff.startswith(("--- ", "diff --git ")):
                raise ValueError("expected a supported pack unified diff")
            try:
                receipt = (
                    remote(args.worker_url, problem, attempt, diff)
                    if args.worker_url is not None
                    else local(problem, attempt, diff, reason, witness_messages_sha256(row))
                )
            except NoGrade as exc:
                ungraded += 1
                line = f"NO GRADE: {problem} {attempt}: {exc}"
                print(line.encode("unicode_escape").decode(), file=sys.stderr)
                continue
            results.append(receipt.model_dump_json() + "\n")
        staging: Path | None = None
        try:
            with NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as stream:
                staging = Path(stream.name)
                stream.writelines(results)
                stream.flush()
                os.fsync(stream.fileno())
            umask = os.umask(0)
            os.umask(umask)
            staging.chmod(0o666 & ~umask)
            atomic_place_new(staging, args.out)
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)
    except MissingToolchain:
        parser.error(
            f"{RUST} needs rustc, cc and prlimit in /usr/bin of the sandbox; nothing was graded"
        )
    except (
        KeyError,
        ValueError,
        OSError,
        http.client.HTTPException,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(f"pack replay failed ({type(exc).__name__}); no isolation fallback")
    return int(ungraded > 0)


if __name__ == "__main__":
    raise SystemExit(main())
