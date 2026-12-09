#!/usr/bin/env python3
"""Adversarial ``interrogate`` PR audit runner.

Implements the pstack ``interrogate`` evidence rule: only findings backed by an
executed reproduction command and observed failure survive. Speculative claims,
unrun style complaints, or repro commands that exit 0 are dropped.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_STREAM_BYTES = 8192
MAX_CLAIMS_BYTES = 1024 * 1024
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
_ALLOWED_ENV_PREFIXES = ("LC_", "UV_", "PYTHON", "PYTEST_", "RUFF_", "PYRIGHT_", "NODE_", "PNPM_")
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
        if _SENSITIVE_KEY_RE.search(key):
            continue
        if key in _ALLOWED_ENV_KEYS or key.startswith(_ALLOWED_ENV_PREFIXES):
            env[key] = value
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _bound_utf8(text: str, max_bytes: int = MAX_STREAM_BYTES) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    room = max(0, max_bytes - len(_TRUNCATION_MARKER))
    return encoded[:room].decode("utf-8", errors="ignore") + _TRUNCATION_MARKER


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


def _run_repro(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    env: dict[str, str],
) -> tuple[int, str, str, bool]:
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name != "nt"),
    )
    try:
        stdout_text, stderr_text = proc.communicate(timeout=max(0.05, timeout_seconds))
        return proc.returncode, stdout_text, stderr_text, False
    except subprocess.TimeoutExpired:
        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        _kill_group(proc.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.15)
        _kill_group(proc.pid, sigkill)
        try:
            stdout_text, stderr_text = proc.communicate(timeout=1.0)
        except subprocess.TimeoutExpired:
            stdout_text, stderr_text = "", ""
        return 124, stdout_text or "", stderr_text or "", True


def evaluate_claim(
    claim: InterrogateClaim,
    *,
    cwd: Path = ROOT,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    env: dict[str, str] | None = None,
) -> EvaluatedClaim:
    """Execute one claim's repro command and classify it as PROVEN or DROPPED."""
    if not claim.repro_command or any(not tok.strip() for tok in claim.repro_command):
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason="no valid repro_command provided",
        )

    run_env = _sanitized_env() if env is None else env
    t0 = time.monotonic()
    try:
        rc, raw_out, raw_err, timed_out = _run_repro(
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
    bounded_out = _bound_utf8(raw_out)
    bounded_err = _bound_utf8(raw_err)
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

    if claim.expected_failure_pattern is not None:
        try:
            matched = re.search(claim.expected_failure_pattern, combined) is not None
        except re.error as exc:
            return EvaluatedClaim(
                claim=claim,
                status="DROPPED",
                reason=f"invalid expected_failure_pattern regex: {exc}",
                returncode=rc,
                stdout=bounded_out,
                stderr=bounded_err,
                duration_seconds=duration,
            )
        if not matched:
            return EvaluatedClaim(
                claim=claim,
                status="DROPPED",
                reason="repro output did not match expected_failure_pattern",
                returncode=rc,
                stdout=bounded_out,
                stderr=bounded_err,
                duration_seconds=duration,
            )

    if not claim.expect_nonzero_exit and claim.expected_failure_pattern is None:
        return EvaluatedClaim(
            claim=claim,
            status="DROPPED",
            reason="claim with expect_nonzero_exit=false requires expected_failure_pattern",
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
    return EvaluatedClaim(
        claim=claim,
        status="PROVEN",
        reason=f"repro reproduced with exit code {rc}",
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

    parsed: object = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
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
        cid = d.get("claim_id")
        title = d.get("title")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("claim_id must be a non-empty string")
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
        if raw_pat is not None and not isinstance(raw_pat, str):
            raise ValueError(f"claim {cid!r} expected_failure_pattern must be a string or null")

        raw_nonzero = d.get("expect_nonzero_exit", True)
        if not isinstance(raw_nonzero, bool):
            raise ValueError(f"claim {cid!r} expect_nonzero_exit must be boolean")

        claims.append(
            InterrogateClaim(
                claim_id=cid.strip(),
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
        help="Per-claim wall-clock timeout in seconds.",
    )
    parser.add_argument(
        "--fail-on-proven-blocking",
        action="store_true",
        help="Exit 1 if any blocking claim is proven.",
    )
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        print("error: --timeout must be > 0", file=sys.stderr)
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
