#!/usr/bin/env python3
"""Adversarial ``interrogate`` PR audit runner.

Implements the pstack ``interrogate`` evidence rule: only findings backed by an
executed reproduction command and observed failure survive. Speculative claims,
unrun style complaints, or repro commands that exit 0 without matching a real
non-empty failure literal are dropped.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal, cast

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_TIMEOUT_SECONDS = 300.0
MAX_STREAM_BYTES = 8192
MAX_CLAIMS_BYTES = 1024 * 1024
_READ_CHUNK_BYTES = 4096
_TRUNCATION_MARKER = "...[truncated]"

Severity = Literal["blocking", "non_blocking"]
ClaimStatus = Literal["PROVEN", "DROPPED"]

_ALLOWED_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "TZ",
        "TERM",
        "TMPDIR",
        "TEMP",
        "TMP",
        "VIRTUAL_ENV",
        "CI",
    }
)
_ALLOWED_ENV_PREFIXES = ("LC_", "RUFF_", "PYRIGHT_", "PNPM_")
_DENIED_ENV_KEYS = frozenset(
    {
        "PYTHONSTARTUP",
        "PYTHONPATH",
        "PYTHONINSPECT",
        "NODE_OPTIONS",
        "PYTEST_ADDOPTS",
    }
)
_DENIED_ENV_PREFIXES = ("UV_INDEX", "UV_PUBLISH", "PIP_INDEX")
_SENSITIVE_KEY_RE = re.compile(
    r"(^|_)(API_?KEYS?|ACCESS_?KEYS?|PRIVATE_?KEYS?|SECRETS?|TOKENS?|PASSWORDS?|PASSWD|CREDENTIALS?|AUTH|COOKIES?)(_|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InterrogateClaim:
    """Single review claim to verify by executing its repro command."""

    claim_id: str
    title: str
    severity: Severity = "blocking"
    file_path: str = ""
    line: int | None = None
    repro_command: tuple[str, ...] = ()
    expected_failure_pattern: str | None = None
    expect_nonzero_exit: bool = True


@dataclass(frozen=True)
class EvaluatedClaim:
    """Outcome of executing (or dropping) a single review claim."""

    claim: InterrogateClaim
    status: ClaimStatus
    reason: str
    returncode: int | None = None
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0
    evidence_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "claim_id": self.claim.claim_id,
            "title": self.claim.title,
            "severity": self.claim.severity,
            "file_path": self.claim.file_path,
            "line": self.claim.line,
            "repro_command": list(self.claim.repro_command),
            "status": self.status,
            "reason": self.reason,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": self.duration_seconds,
            "evidence_sha256": self.evidence_sha256,
        }


@dataclass(frozen=True)
class InterrogateReport:
    """Consolidated interrogate audit result."""

    proven: tuple[EvaluatedClaim, ...]
    dropped: tuple[EvaluatedClaim, ...]

    @property
    def has_proven_blocking(self) -> bool:
        return any(item.claim.severity == "blocking" for item in self.proven)

    def to_dict(self) -> dict[str, object]:
        return {
            "proven_count": len(self.proven),
            "dropped_count": len(self.dropped),
            "has_proven_blocking": self.has_proven_blocking,
            "proven": [item.to_dict() for item in self.proven],
            "dropped": [item.to_dict() for item in self.dropped],
        }


def _sanitized_env(source: dict[str, str] | None = None) -> dict[str, str]:
    parent = dict(os.environ) if source is None else source
    env: dict[str, str] = {}
    for key, value in sorted(parent.items()):
        upper = key.upper()
        if (
            upper in _DENIED_ENV_KEYS
            or upper.startswith(_DENIED_ENV_PREFIXES)
            or _SENSITIVE_KEY_RE.search(key)
        ):
            continue
        if key in _ALLOWED_ENV_KEYS or key.startswith(_ALLOWED_ENV_PREFIXES):
            env[key] = value
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _decode_bounded_stream(buf: bytearray, truncated: bool, max_bytes: int) -> str:
    if not truncated and len(buf) <= max_bytes:
        return buf.decode("utf-8", errors="replace")
    room = max(0, max_bytes - len(_TRUNCATION_MARKER))
    return bytes(buf[:room]).decode("utf-8", errors="ignore") + _TRUNCATION_MARKER


def _kill_group(pid: int, sig: int) -> None:
    if pid <= 0:
        return
    if os.name != "nt":
        try:
            os.killpg(pid, sig)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return
            raise
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, sig)


def _drain_stream_bounded(
    stream: IO[bytes] | None,
    max_bytes: int,
    out_buf: bytearray,
    trunc_flag: list[bool],
) -> None:
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            remaining = max_bytes - len(out_buf)
            if remaining > 0:
                if len(chunk) <= remaining:
                    out_buf.extend(chunk)
                else:
                    out_buf.extend(chunk[:remaining])
                    trunc_flag[0] = True
            else:
                trunc_flag[0] = True
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            stream.close()


def _run_repro(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    env: dict[str, str],
) -> tuple[int, str, str, bool]:
    """Run ``cmd`` in a new process group with O(MAX_STREAM_BYTES) pipe memory.

    Note: ``os.killpg`` terminates the child's process group on timeout; a
    grandchild that explicitly detaches via ``setsid`` is outside the group.
    """
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name != "nt"),
    )
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_trunc = [False]
    stderr_trunc = [False]

    t_out = threading.Thread(
        target=_drain_stream_bounded,
        args=(proc.stdout, MAX_STREAM_BYTES, stdout_buf, stdout_trunc),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream_bounded,
        args=(proc.stderr, MAX_STREAM_BYTES, stderr_buf, stderr_trunc),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        rc = proc.wait(timeout=max(0.05, timeout_seconds))
    except subprocess.TimeoutExpired:
        timed_out = True
        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        _kill_group(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.15)
        _kill_group(proc.pid, sigkill)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)
        rc = 124

    t_out.join(timeout=0.5)
    t_err.join(timeout=0.5)

    out_text = _decode_bounded_stream(stdout_buf, stdout_trunc[0], MAX_STREAM_BYTES)
    err_text = _decode_bounded_stream(stderr_buf, stderr_trunc[0], MAX_STREAM_BYTES)
    return rc, out_text, err_text, timed_out


def evaluate_claim(
    claim: InterrogateClaim,
    *,
    cwd: Path = ROOT,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    env: dict[str, str] | None = None,
) -> EvaluatedClaim:
    """Execute one claim's repro command and classify it as PROVEN or DROPPED.

    ``expected_failure_pattern`` is matched as a literal non-empty substring
    (O(N), zero ReDoS surface).
    """
    if (
        not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
        or timeout_seconds > MAX_TIMEOUT_SECONDS
    ):
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason=f"invalid timeout_seconds: {timeout_seconds!r}",
        )
    if not claim.repro_command or any(not tok.strip() for tok in claim.repro_command):
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason="no valid repro_command provided",
        )
    if claim.expected_failure_pattern is not None and not claim.expected_failure_pattern.strip():
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason="expected_failure_pattern must be non-empty when specified",
        )
    if not claim.expect_nonzero_exit and claim.expected_failure_pattern is None:
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason="claim with expect_nonzero_exit=false requires non-empty expected_failure_pattern",
        )

    run_env = _sanitized_env() if env is None else env
    t0 = time.monotonic()
    try:
        rc, bounded_out, bounded_err, timed_out = _run_repro(
            claim.repro_command,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            env=run_env,
        )
    except OSError as exc:
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason=f"repro command failed to execute: {exc}",
            duration_seconds=round(time.monotonic() - t0, 3),
        )

    duration = round(time.monotonic() - t0, 3)
    combined = f"{bounded_out}\n{bounded_err}"

    if timed_out:
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason=f"repro command timed out after {timeout_seconds}s",
            returncode=rc,
            timed_out=True,
            stdout=bounded_out,
            stderr=bounded_err,
            duration_seconds=duration,
        )

    if claim.expect_nonzero_exit and rc == 0:
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason="repro command exited 0; claimed failure did not reproduce",
            returncode=rc,
            stdout=bounded_out,
            stderr=bounded_err,
            duration_seconds=duration,
        )

    if (
        claim.expected_failure_pattern is not None
        and claim.expected_failure_pattern not in combined
    ):
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason="repro output did not contain expected_failure_pattern literal",
            returncode=rc,
            stdout=bounded_out,
            stderr=bounded_err,
            duration_seconds=duration,
        )

    digest_payload = json.dumps(
        {
            "claim_id": claim.claim_id,
            "cmd": list(claim.repro_command),
            "returncode": rc,
            "stdout": bounded_out,
            "stderr": bounded_err,
        },
        sort_keys=True,
    )
    evidence_sha = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()
    reason = (
        f"repro reproduced with exit code {rc}"
        if rc != 0
        else "pattern-only match with exit code 0"
    )
    return EvaluatedClaim(
        claim=claim,
        status="PROVEN",
        reason=reason,
        returncode=rc,
        stdout=bounded_out,
        stderr=bounded_err,
        duration_seconds=duration,
        evidence_sha256=evidence_sha,
    )


def run_interrogate(
    claims: Sequence[InterrogateClaim],
    *,
    cwd: Path = ROOT,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> InterrogateReport:
    """Evaluate all claims and partition into proven findings vs. dropped claims."""
    env = _sanitized_env()
    proven: list[EvaluatedClaim] = []
    dropped: list[EvaluatedClaim] = []
    for claim in claims:
        result = evaluate_claim(claim, cwd=cwd, timeout_seconds=timeout_seconds, env=env)
        if result.status == "PROVEN":
            proven.append(result)
        else:
            dropped.append(result)
    return InterrogateReport(proven=tuple(proven), dropped=tuple(dropped))


def load_claims_file(path: Path) -> tuple[InterrogateClaim, ...]:
    """Load and validate a JSON manifest of interrogate claims (fail-closed)."""
    raw = path.read_bytes()
    if len(raw) > MAX_CLAIMS_BYTES:
        raise ValueError(f"claims file exceeds {MAX_CLAIMS_BYTES} bytes")

    def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        parsed: object = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"malformed claims manifest: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("claims manifest must be a JSON object with a 'claims' list")
    parsed_dict = cast(dict[str, object], parsed)
    raw_claims = parsed_dict.get("claims")
    if not isinstance(raw_claims, list):
        raise ValueError("claims manifest requires list field 'claims'")

    claims: list[InterrogateClaim] = []
    seen_ids: set[str] = set()
    for item in cast(list[object], raw_claims):
        if not isinstance(item, dict):
            raise ValueError("each claim must be a JSON object")
        d = cast(dict[str, object], item)
        raw_cid = d.get("claim_id")
        title = d.get("title")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise ValueError("claim_id must be a non-empty string")
        cid = raw_cid.strip()
        if cid in seen_ids:
            raise ValueError(f"duplicate claim_id: {cid!r}")
        seen_ids.add(cid)
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"claim {cid!r} title must be a non-empty string")

        raw_sev = d.get("severity", "blocking")
        if raw_sev == "blocking":
            severity: Severity = "blocking"
        elif raw_sev == "non_blocking":
            severity = "non_blocking"
        else:
            raise ValueError(f"claim {cid!r} has invalid severity: {raw_sev!r}")

        raw_file = d.get("file_path", "")
        if not isinstance(raw_file, str):
            raise ValueError(f"claim {cid!r} file_path must be a string")

        raw_line = d.get("line")
        if raw_line is not None and (
            isinstance(raw_line, bool) or not isinstance(raw_line, int) or raw_line < 1
        ):
            raise ValueError(f"claim {cid!r} line must be a positive int or null")

        raw_cmd = d.get("repro_command", [])
        if raw_cmd is None:
            cmd: tuple[str, ...] = ()
        elif isinstance(raw_cmd, list) and all(
            isinstance(tok, str) for tok in cast(list[object], raw_cmd)
        ):
            cmd = tuple(cast(list[str], raw_cmd))
        else:
            raise ValueError(f"claim {cid!r} repro_command must be a list of strings")

        raw_pat = d.get("expected_failure_pattern")
        if raw_pat is not None and (not isinstance(raw_pat, str) or not raw_pat.strip()):
            raise ValueError(
                f"claim {cid!r} expected_failure_pattern must be a non-empty string or null"
            )

        raw_nonzero = d.get("expect_nonzero_exit", True)
        if not isinstance(raw_nonzero, bool):
            raise ValueError(f"claim {cid!r} expect_nonzero_exit must be boolean")

        claims.append(
            InterrogateClaim(
                claim_id=cid,
                title=title.strip(),
                severity=severity,
                file_path=raw_file,
                line=raw_line,
                repro_command=cmd,
                expected_failure_pattern=raw_pat,
                expect_nonzero_exit=raw_nonzero,
            )
        )
    return tuple(claims)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run adversarial interrogate verification over review claims."
    )
    parser.add_argument("--claims", required=True, help="Path to claims JSON manifest.")
    parser.add_argument("--cwd", default=str(ROOT), help="Working directory for repro commands.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-claim wall-clock timeout in seconds (0 < timeout <= {MAX_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--fail-on-proven-blocking",
        action="store_true",
        help="Exit 1 if any blocking claim is proven.",
    )
    args = parser.parse_args(argv)

    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.timeout > MAX_TIMEOUT_SECONDS:
        print(
            f"error: --timeout must be finite, > 0, and <= {MAX_TIMEOUT_SECONDS}",
            file=sys.stderr,
        )
        return 2
    try:
        claims = load_claims_file(Path(args.claims))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = run_interrogate(claims, cwd=Path(args.cwd).resolve(), timeout_seconds=args.timeout)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    if args.fail_on_proven_blocking and report.has_proven_blocking:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
