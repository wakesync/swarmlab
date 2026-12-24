#!/usr/bin/env python3
"""Prove, from inside the formal guest VM, that Dafny, Z3, Lean 4 and Lake work offline.

Run as uid 1000 inside the Firecracker guest:

    formal-selfcheck
    formal-selfcheck --json

Prints one PASS or FAIL line per check (or a JSON summary with --json) and exits
nonzero if any required check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

EXPECTED_DAFNY_PREFIX = "4.11.0"
EXPECTED_Z3_SUBSTRING = "Z3 version 4.12.6"
EXPECTED_LEAN_SUBSTRING = "Lean (version 4.14.0"
EXPECTED_LAKE_SUBSTRING = "Lean version 4.14.0"
LEAN_TOOLCHAIN = "leanprover/lean4:v4.14.0"

SMOKE_DAFNY_SOURCE = """\
method SmokeAdd(x: int) returns (y: int)
  ensures y == x + 1
{
  y := x + 1;
}
"""

SMOKE_LEAN_LAKEFILE = """\
name = "FormalSmoke"
defaultTargets = ["FormalSmoke"]

[[lean_lib]]
name = "FormalSmoke"
"""

SMOKE_LEAN_SOURCE = """\
theorem smoke_add_zero (n : Nat) : n + 0 = n := by
  exact Nat.add_zero n
"""


@dataclass(frozen=True)
class CheckOutcome:
    name: str
    ok: bool
    detail: str = ""


def _offline_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.setdefault("TMPDIR", "/tmp")
    env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    env["DOTNET_NOLOGO"] = "1"
    env["DOTNET_SYSTEM_GLOBALIZATION_INVARIANT"] = "1"
    env.setdefault("DOTNET_CLI_HOME", "/tmp/.dotnet")
    env.setdefault("DOTNET_BUNDLE_EXTRACT_BASE_DIR", "/tmp/.dotnet-bundle")
    env["ELAN_HOME"] = "/nonexistent"
    env["UV_OFFLINE"] = "1"
    return env


def check_loopback() -> CheckOutcome:
    with socket.create_server(("127.0.0.1", 0)) as server:

        def echo() -> None:
            conn, _ = server.accept()
            with conn:
                conn.sendall(conn.recv(16))

        thread = threading.Thread(target=echo, daemon=True)
        thread.start()
        host = ("localhost", server.getsockname()[1])
        with socket.create_connection(host, timeout=5) as client:
            client.sendall(b"ping")
            ok = client.recv(16) == b"ping"
        thread.join(5)
        return CheckOutcome("loopback", ok, "127.0.0.1 echo" if ok else "echo mismatch")


def check_only_loopback() -> CheckOutcome:
    net_dir = Path("/sys/class/net")
    up = sorted(
        p.name
        for p in net_dir.iterdir()
        if (p / "flags").is_file() and int((p / "flags").read_text(encoding="utf-8"), 16) & 1
    )
    ok = up == ["lo"]
    return CheckOutcome("only lo is up", ok, f"interfaces={up}")


def check_read_only_root() -> CheckOutcome:
    ok = bool(os.statvfs("/").f_flag & os.ST_RDONLY)
    return CheckOutcome("read-only root", ok, "ST_RDONLY set" if ok else "root is writable")


def _run_tool(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout: float = 120.0,
    payload: str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=cwd,
        env=_offline_env(env),
        stdin=subprocess.DEVNULL if payload is None else None,
        input=payload,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def check_dafny_version(env: dict[str, str] | None = None) -> CheckOutcome:
    done = _run_tool(("dafny", "--version"), timeout=60.0, env=env)
    text = (done.stdout + "\n" + done.stderr).strip()
    ok = done.returncode == 0 and text.partition("+")[0] == EXPECTED_DAFNY_PREFIX
    return CheckOutcome("dafny --version", ok, text[:240])


def check_z3_version(env: dict[str, str] | None = None) -> CheckOutcome:
    done = _run_tool(("z3", "--version"), timeout=30.0, env=env)
    text = (done.stdout + "\n" + done.stderr).strip()
    ok = done.returncode == 0 and text.startswith(EXPECTED_Z3_SUBSTRING + " -")
    return CheckOutcome("z3 --version", ok, text[:240])


# Dafny 4.11.0 uses its bundled Z3, covered by the pinned Dafny archive SHA-256.
# Standalone Z3 is pinned separately and must solve independently.
def check_z3_sat(env: dict[str, str] | None = None) -> CheckOutcome:
    done = _run_tool(
        ("z3", "-in"), timeout=30, env=env, payload="(set-logic QF_LIA)\n(check-sat)\n"
    )
    return CheckOutcome(
        "z3 check-sat",
        done.returncode == 0 and done.stdout.strip() == "sat",
        (done.stdout + done.stderr)[:240],
    )


def check_lean_version(env: dict[str, str] | None = None) -> CheckOutcome:
    done = _run_tool(("lean", "--version"), timeout=30.0, env=env)
    text = (done.stdout + "\n" + done.stderr).strip()
    ok = done.returncode == 0 and text.startswith(EXPECTED_LEAN_SUBSTRING + ",")
    return CheckOutcome("lean --version (v4.14.0)", ok, text[:240])


def check_lake_version(env: dict[str, str] | None = None) -> CheckOutcome:
    done = _run_tool(("lake", "--version"), timeout=30.0, env=env)
    text = (done.stdout + "\n" + done.stderr).strip()
    ok = done.returncode == 0 and text == f"Lake version 5.0.0-410fab7 ({EXPECTED_LAKE_SUBSTRING})"
    return CheckOutcome("lake --version (v4.14.0)", ok, text[:240])


def check_dafny_offline_proof(env: dict[str, str] | None = None) -> CheckOutcome:
    with tempfile.TemporaryDirectory(prefix="formal-smoke-dafny-") as tmp:
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "verifier").mkdir()
        (root / "src" / "smoke.dfy").write_text(SMOKE_DAFNY_SOURCE, encoding="utf-8")
        (root / "verifier" / "dfyconfig.toml").write_text(
            'includes = ["../src/smoke.dfy"]\n', encoding="utf-8"
        )
        done = _run_tool(
            ("dafny", "verify", "verifier/dfyconfig.toml"),
            cwd=root,
            timeout=120.0,
            env=env,
        )
    text = (done.stdout + "\n" + done.stderr).strip()
    ok = done.returncode == 0 and "1 verified, 0 errors" in text
    return CheckOutcome("dafny offline proof", ok, text[-240:])


def check_lean4_offline_proof(env: dict[str, str] | None = None) -> CheckOutcome:
    with tempfile.TemporaryDirectory(prefix="formal-smoke-lean4-") as tmp:
        root = Path(tmp)
        (root / "lean-toolchain").write_text(LEAN_TOOLCHAIN + "\n", encoding="utf-8")
        (root / "lakefile.toml").write_text(SMOKE_LEAN_LAKEFILE, encoding="utf-8")
        (root / "FormalSmoke.lean").write_text(SMOKE_LEAN_SOURCE, encoding="utf-8")
        direct = _run_tool(("lean", "FormalSmoke.lean"), cwd=root, timeout=120.0, env=env)
        direct_out = (direct.stdout + "\n" + direct.stderr).strip()
        if direct.returncode != 0 or "error:" in direct_out.lower():
            return CheckOutcome("lean4 offline proof", False, f"lean failed: {direct_out[-240:]}")
        lake = _run_tool(
            ("lake", "env", "lean", "FormalSmoke.lean"),
            cwd=root,
            timeout=120.0,
            env=env,
        )
        lake_out = (lake.stdout + "\n" + lake.stderr).strip()
        ok = lake.returncode == 0 and "error:" not in lake_out.lower()
        return CheckOutcome("lean4 offline proof", ok, lake_out[-240:] or "verified")


def run_checks(
    *,
    include_guest_isolation: bool = True,
    env: dict[str, str] | None = None,
) -> list[CheckOutcome]:
    checks: list[Callable[[], CheckOutcome]] = []
    if include_guest_isolation:
        checks.extend(
            [
                lambda: CheckOutcome("uid 1000", os.getuid() == 1000, f"uid={os.getuid()}"),
                lambda: CheckOutcome(
                    "python 3.12",
                    sys.version_info[:2] == (3, 12),
                    f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                ),
                check_read_only_root,
                check_only_loopback,
                check_loopback,
            ]
        )
    else:
        checks.append(
            lambda: CheckOutcome(
                "python >=3.12",
                sys.version_info >= (3, 12),
                f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            )
        )
    checks.extend(
        [
            lambda: check_dafny_version(env),
            lambda: check_z3_version(env),
            lambda: check_z3_sat(env),
            lambda: check_lean_version(env),
            lambda: check_lake_version(env),
            lambda: check_dafny_offline_proof(env),
            lambda: check_lean4_offline_proof(env),
        ]
    )
    outcomes: list[CheckOutcome] = []
    for fn in checks:
        try:
            outcomes.append(fn())
        except (OSError, subprocess.SubprocessError) as exc:
            outcomes.append(
                CheckOutcome(
                    getattr(fn, "__name__", "check"), False, f"{type(exc).__name__}: {exc}"
                )
            )
    return outcomes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify offline formal toolchains inside guest VM."
    )
    parser.add_argument(
        "--allow-host",
        action="store_true",
        help="skip Firecracker guest isolation assertions (uid/ro-root/no-egress)",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON report")
    args = parser.parse_args(argv)
    outcomes = run_checks(include_guest_isolation=not args.allow_host)
    passed = all(item.ok for item in outcomes)
    if args.json:
        payload = {
            "ok": passed,
            "checks": [
                {"name": item.name, "ok": item.ok, "detail": item.detail} for item in outcomes
            ],
        }
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    else:
        for item in outcomes:
            status = "PASS" if item.ok else "FAIL"
            suffix = f" ({item.detail})" if item.detail else ""
            sys.stdout.write(f"{status} {item.name}{suffix}\n")
        sys.stdout.flush()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
