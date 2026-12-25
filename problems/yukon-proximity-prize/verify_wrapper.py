"""One-shot offline Witness guest entrypoint. Never execute checkout scripts from cwd."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from typing import cast

BASE = "99fd12caf99385d85932f4c3e3d5b7f77000be69"
FROZEN = "47b386c329d59c9a04830bf232919f9e7e3d00e97edd92740d3762b76ed7d5dd"
TOOLCHAIN = "leanprover/lean4:v4.36.0"
STAGE = Path("/srv/proximity-benchmark")
RUNTIME = Path("/srv/swarmlab-verifier/proximity-runtime.json")
LEAN_BIN = Path("/opt/lean/bin")
TOOLS = (
    ".benchmark-tools/comparator/.lake/build/bin/comparator",
    ".benchmark-tools/comparator/.lake/packages/lean4export/.lake/build/bin/lean4export",
    ".benchmark-tools/landrun/landrun",
)
SYSTEMCTL = "/usr/bin/systemctl"
SYSTEMD_RUN = "/usr/bin/systemd-run"
TIMEOUT = 28_800  # Upstream challenge window, excluding its service queue.
LIMIT = 1 << 20


class GuestError(RuntimeError):
    """Prerequisite or resource failure, not a result about the proof."""


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def directory(path: Path) -> None:
    require(path.is_dir() and path.resolve() == path, "missing or linked directory")


def regular(path: Path, limit: int) -> None:
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and info.st_size <= limit
        and path.resolve() == path,
        "linked, special or oversized file",
    )


def read(path: Path, limit: int = LIMIT) -> bytes:
    regular(path, limit)
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, "oversized input")
    return data


def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON field")
    return obj


def number(raw: str) -> Decimal:
    require(
        bool(re.fullmatch(r"-?\d{1,20}(?:\.\d{1,25})?(?:[eE][+-]?\d{1,3})?", raw)), "invalid number"
    )
    return Decimal(raw)


def obj(data: object) -> dict[str, object]:
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    return cast(dict[str, object], data)


def load(path: Path) -> dict[str, object]:
    return obj(
        json.loads(
            read(path, 65536).decode(),
            object_pairs_hook=pairs,
            parse_float=number,
            parse_constant=number,
        )
    )


def submission(root: Path, lower: bool, domain: int) -> tuple[dict[str, bytes], int, str]:
    directory(root)
    claim_file = "radius.txt" if lower else "unsafe-index.txt"
    data: dict[str, bytes] = {}
    remaining = 64 * LIMIT
    for path in root.iterdir():
        name = path.name
        scalar = name in ("score.txt", claim_file)
        require(
            len(data) < 4096
            and (
                scalar
                or (
                    bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,199}\.lean", name))
                    and name.lower() != "lakefile.lean"
                )
            ),
            "invalid submission artifact",
        )
        data[name] = read(path, min(remaining, 128 if scalar else LIMIT))
        remaining -= len(data[name])
    require("Solution.lean" in data, "missing Solution.lean")
    score = data["score.txt"].decode("ascii").removesuffix("\n")
    claim = data[claim_file].decode("ascii").removesuffix("\n")
    require(
        bool(re.fullmatch("0|[1-9][0-9]{0,4}", score)) and int(score) <= 12800, "invalid centibits"
    )
    if lower:
        m = re.fullmatch("([1-9][0-9]{0,18})/([1-9][0-9]{0,18})", claim)
        require(m is not None and int(m[1]) < int(m[2]) < 2**63, "invalid radius")
    else:
        require(
            bool(re.fullmatch("[1-9][0-9]{0,6}", claim)) and int(claim) <= domain // 2,
            "invalid index",
        )
    return data, int(score), claim


def frozen_digest() -> str:
    # Allow no extra files (not even importable Python caches) in the source slice.
    hashes: dict[str, str] = {}
    for folder in ("", "scripts", "benchmark", "ProximityPrize", "ProximityPrize/Benchmark"):
        parent = STAGE / folder
        directory(parent)
        for path in parent.iterdir():
            rel = path.relative_to(STAGE).as_posix()
            if rel in (
                "scripts",
                "benchmark",
                "ProximityPrize",
                "ProximityPrize/Benchmark",
                ".benchmark-tools",
                ".lake",
                ".yukon",
            ):
                directory(path)
                continue
            require(len(hashes) < 64, "unexpected frozen files")
            hashes[rel] = hashlib.sha256(read(path)).hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def preflight() -> None:
    require(
        sys.platform == "linux" and (LEAN_BIN / "lean").is_file(),
        "Linux guest with prebuilt Lean required",
    )
    require(os.access(SYSTEMD_RUN, os.X_OK), "systemd-run required")
    runtime = load(RUNTIME)
    require(runtime["sourceRef"] == BASE, "wrong baked checkout")
    directory(STAGE / ".lake")
    require(frozen_digest() == FROZEN, "frozen source digest mismatch")
    expected = obj(runtime["sha256"])
    for tool in (
        *(LEAN_BIN / name for name in ("lean", "lake", "leanchecker")),
        *(STAGE / name for name in TOOLS),
    ):
        regular(tool, 512 * LIMIT)
        with tool.open("rb") as stream:
            require(
                os.access(tool, os.X_OK)
                and hashlib.file_digest(stream, "sha256").hexdigest() == expected[str(tool)],
                "missing or incorrect tool digest",
            )


def run(selector: str) -> None:
    def terminate(_sig: int, _frame: object) -> None:
        raise GuestError("benchmark terminated")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        _run(selector)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _run(selector: str) -> None:
    # A systemd transient service leaves the shell process group. Give it a
    # known name and a manager-enforced deadline as well as killing the group.
    unit = f"proximity-{os.getpid()}.service"
    with tempfile.TemporaryDirectory(dir=STAGE) as temp:
        shim = Path(temp) / "systemd-run"
        shim.write_text(
            f'#!/bin/sh\nexec "{SYSTEMD_RUN}" --collect '
            "--property=ProtectSystem=strict --property=NoNewPrivileges=yes "
            f"--property=ReadWritePaths={STAGE}/.lake "
            f'--unit={unit} --property=RuntimeMaxSec={TIMEOUT} "$@"\n'
        )
        shim.chmod(0o700)
        env = {
            "PATH": f"{temp}:{LEAN_BIN}:/usr/bin:/bin",
            "HOME": temp,
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "GITHUB_SHA": BASE,
            "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}",
        }
        manager = subprocess.run(
            [SYSTEMCTL, "--user", "show", "--property=Version"],
            env=env,
            timeout=5,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if manager.returncode:
            raise GuestError("systemd user manager unavailable")
        deadline = time.monotonic() + TIMEOUT
        with (
            selectors.DefaultSelector() as poll,
            subprocess.Popen(
                ["./benchmark.sh", selector],
                cwd=STAGE,
                env=env,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ) as child,
        ):
            try:
                assert child.stdout is not None
                poll.register(child.stdout, selectors.EVENT_READ)
                remaining = 4 * LIMIT
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0 or not poll.select(left):
                        raise GuestError("benchmark timeout")
                    chunk = os.read(child.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise GuestError("benchmark output limit")
                if child.wait(timeout=max(0, deadline - time.monotonic())) != 0:
                    raise subprocess.CalledProcessError(child.returncode, child.args)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                if child.returncode is None:
                    subprocess.run(
                        [SYSTEMCTL, "--user", "stop", unit],
                        env=env,
                        timeout=5,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )


def verify(track: str) -> float:
    match = re.fullmatch("(binary-)?irs-reduction-threshold-(lower|upper)", track)
    if not match:
        raise ValueError("unknown track")
    binary, side = match.groups()
    lower = side == "lower"
    domain = 2 ** (21 if binary else 18)
    rel = "ProximityPrize/Submission" + ("Binary" if binary else "") + side.title()
    data, cents, claim = submission(Path.cwd() / rel, lower, domain)
    try:
        preflight()
        dest = STAGE / rel
        dest.mkdir()
        for name, content in data.items():
            (dest / name).write_bytes(content)
        output = STAGE / ".yukon" / f"{track}-score.json"
        output.parent.mkdir(exist_ok=True)
        output.unlink(missing_ok=True)
        output.with_suffix(".json.tmp").unlink(missing_ok=True)
        run((binary or "") + side)
    except (KeyError, OSError, RecursionError, ValueError) as exc:
        # A nonzero benchmark is a verification failure, not a bake failure.
        raise GuestError(str(exc)) from exc
    directory(output.parent)
    result = load(output)
    metrics = obj(result["metrics"])
    kind = "floor" if lower else "ceiling"
    theorem = (
        "ProximityPrize.Benchmark"
        + (".Binary" if binary else "")
        + ("" if lower else ".Upper")
        + ".candidate"
    )
    expected: dict[str, object] = {
        "track": track,
        "theorem": theorem,
        "metric": f"threshold_spot_{kind}_centibits",
        "direction": f"induced-spot-check-bit-{kind}",
        "leanToolchain": TOOLCHAIN,
        "submissionRev": BASE,
        "centibits": cents,
        "domainSize": domain,
        "repetitions": 128,
        "verificationAuthority": "local-comparator-diagnostic",
        "verified": False,
        "independentVerified": False,
        "locallyKernelChecked": True,
        "launchEligible": False,
        "axioms": ["propext", "Classical.choice", "Quot.sound"],
    }
    if lower:
        expected["radiusExact"] = claim
    else:
        expected.update(unsafeIndex=int(claim), unsafeRadiusExact=f"{claim}/{domain}")
    require(
        all(type(metrics[k]) is type(v) and metrics[k] == v for k, v in expected.items()),
        "inconsistent local metrics",
    )
    # Local output has no challengeVersion; the frozen challenges.json binds it.
    # Reject extra score/version fields rather than mixing in service records.
    ancillary = {
        "bits",
        "field",
        "code",
        "totalDimension",
        "interleaving",
        "baseDimension",
        "domainKind",
        "arklibRev",
        "compPolyRev",
        "compPolyUrl",
        "claimKind",
        "reductionQuantity",
        "spotCheckExpression",
    }
    ancillary.update(
        {"radius", "reductionErrorTarget", "winningSetRelation"}
        if lower
        else {"unsafeRadius", "winningSetTarget"}
    )
    bits = Decimal(cents) / 100
    require(
        set(result) == {"score", "metrics"}
        and set(metrics) <= set(expected) | ancillary
        and all(
            type(v) in (int, Decimal) and v == bits for v in (result["score"], metrics["bits"])
        ),
        "inconsistent score",
    )
    return cents / 100


def main() -> int:
    try:
        require(len(sys.argv) == 2, "expected one track")
        score = verify(sys.argv[1])
    except (GuestError, subprocess.TimeoutExpired) as exc:
        sys.stderr.write(f"Proximity verification unavailable: {str(exc)[:200]}\n")
        return 3
    except (ValueError, OSError, KeyError, RecursionError, subprocess.SubprocessError) as exc:
        sys.stderr.write(f"Proximity verification failed: {str(exc)[:200]}\n")
        return 1
    sys.stdout.write(json.dumps({"score": score}, separators=(",", ":"), allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
