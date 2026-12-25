"""Replay train diffs in bubblewrap, or POST to a trusted Firecracker pack endpoint.

Worker protocol: POST {problem_id, attempt_id, diff}, return a VerificationReceipt.
Dev mode executes trusted fixtures only, without isolation, and cannot attest.
"""

import argparse
import hashlib
import http.client
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.contracts.hashing import compute_receipt_id, sha256_text
from swarmlab.contracts.ledger import receipt_id_matches_content
from swarmlab.contracts.models import SandboxKind, Verdict, VerificationReceipt
from swarmlab.rlvr.distill import read_rows, witness_binding, witness_messages_sha256

ROOT = Path(__file__).resolve().parents[1]
CPU = "cpu-perf-regression-v1"
OSS = "oss-ticket-pack-v1"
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
    return r


def local(
    problem: str, attempt: str, diff: str, reason: str | None, digest: str | None = None
) -> VerificationReceipt:
    pack, _, task = problem.partition(":")
    adapters = ROOT / "src/swarmlab/adapters"
    modules = (
        ("cpu_perf_regression.py",) if pack == CPU else ("oss_ticket_pack.py", "_ticket_child.py")
    )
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
    environment = hashlib.sha256((kind + lock + _GUEST).encode())
    for module in modules:
        environment.update(hashlib.sha256((adapters / module).read_bytes()).digest())
    cmd += ["/usr/bin/python3", "-IBS", "-c", _GUEST, guest, "cpu" if pack == CPU else "oss"]
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        proc = subprocess.run(
            cmd,
            cwd=tmp,
            env={"PATH": "/usr/bin:/bin"},
            input=json.dumps([task, diff]),
            text=True,
            capture_output=True,
            timeout=120,
            check=True,
        )
    if proc.stdout not in ("true\n", "false\n"):
        raise ValueError("invalid pack result")
    passed = proc.stdout == "true\n"
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        problem_id=problem,
        attempt_id=attempt,
        patch_sha256=sha256_text(diff),
        verdict=Verdict.PASS if passed else Verdict.FAIL,
        metric_value=float(passed),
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


def main() -> None:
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
    try:
        for row in read_rows(args.source):
            problem, attempt, _ = witness_binding(row)
            pack, _, task = problem.partition(":")
            diff = row["diff"]
            if pack not in (CPU, OSS) or not task or not diff.startswith(("--- ", "diff --git ")):
                raise ValueError("expected a supported pack unified diff")
            receipt = (
                remote(args.worker_url, problem, attempt, diff)
                if args.worker_url is not None
                else local(problem, attempt, diff, reason, witness_messages_sha256(row))
            )
            results.append(receipt.model_dump_json() + "\n")
        with args.out.open("x") as stream:
            stream.writelines(results)
    except (
        KeyError,
        ValueError,
        OSError,
        http.client.HTTPException,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(f"pack replay failed ({type(exc).__name__}); no isolation fallback")


if __name__ == "__main__":
    main()
