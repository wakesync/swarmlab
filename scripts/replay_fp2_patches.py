"""Replay FP2 patches against the pinned FlashProve base, one verdict line per patch.

    PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/replay_fp2_patches.py FLASHPROVE_REPO PATCH...

WARNING: this builds and runs the code in each patch without a sandbox. Run it only inside an
isolated Witness or a disposable VM. The verifier's tools (python3 with numpy, rustup with the
pinned toolchain, make, g++) are looked up in the caller's PATH and RUSTUP_HOME.

FLASHPROVE_REPO must be a full clone. The gate cannot read the pinned commit from a shallow one.

Verdicts:
  survives        the pack's verifier command passed and its output is valid
  rejected        the gate refused the patch, or the verifier failed twice with the same exit
                  code while the unpatched base passed in between
  does not apply  `git apply` refuses the patch on the pinned base
  could not run   anything else: missing tools, timeouts, a base that fails too, or a failure
                  that did not repeat. Read the reason: some of the bench's probes are random,
                  so a bad patch can fail once and then pass.

Exit code: 0 if all survive, 1 if any is rejected or does not apply, 2 if any could not run.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import ProblemSpec, Verdict, fp2
from swarmlab.sandbox.flashprove_mirror import build_narrow_mirror, fp2_budget
from swarmlab.sandbox.local import LocalProcessBackend
from swarmlab.sandbox.protocol import ExecutionRequest

SURVIVES = "survives"
REJECTED = "rejected"
NO_APPLY = "does not apply"
NOT_RUN = "could not run"
# The driver's own codes: 1 is a failed check, 4 a false accept or a broken pin.
# 2 (usage), 3 (missing tool), 124 (deadline) and signals say nothing about the patch.
REJECTING_EXITS = (1, 4)

Result = tuple[str, str]


def _stage(problem: ProblemSpec, repo: Path, root: Path) -> None:
    profile, tree = problem.tags[-2:]
    manifest = build_narrow_mirror(
        repo, root, base_sha=problem.base_sha, budget=fp2_budget(profile)
    )
    if not fp2.fp2_bound(problem) or manifest.tree_sha256 != tree:
        raise ValueError("mirror does not match the reviewed pin")


def _apply(root: Path, patch: str, *options: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ("git", "apply", "--whitespace=nowarn", *options, "-"),
        cwd=root,
        input=patch.encode(),
        capture_output=True,
        timeout=60,
        env={
            "PATH": os.defpath,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CEILING_DIRECTORIES": str(root.parent),
        },
    )


def _bench(problem: ProblemSpec, root: Path) -> Result:
    spec = problem.verifier
    # The backend resets the environment, which would hide a rustup outside the system folders.
    kept = (f"{key}={os.environ[key]}" for key in ("PATH", "RUSTUP_HOME") if key in os.environ)
    command = ("env", *kept, *spec.command)
    out = LocalProcessBackend("FP2 patch replay in an isolated VM").run(
        ExecutionRequest(root, command, spec.timeout_seconds, {})
    )
    if out.timed_out or out.is_truncated:
        return NOT_RUN, "verifier timed out" if out.timed_out else "verifier output truncated"
    if out.returncode:
        verdict = REJECTED if out.returncode in REJECTING_EXITS else NOT_RUN
        return verdict, f"exit {out.returncode}: {out.stderr}"
    if fp2.fp2_invalid_output(problem.problem_id, out.stdout, command=spec.command):
        return REJECTED, "exit 0: " + fp2.fp2_rejection_reason(problem.problem_id)
    return SURVIVES, "exit 0"


def _run(problem: ProblemSpec, repo: Path, patch: str | None) -> Result:
    """One run on a fresh mirror. ``None`` runs the unpatched base."""
    with tempfile.TemporaryDirectory(prefix="fp2-replay-") as tmp:
        root = Path(tmp) / "work"
        _stage(problem, repo, root)
        if patch is not None:
            check = _apply(root, patch, "--check")
            if check.returncode == 1:
                return NO_APPLY, check.stderr.decode(errors="replace")
            gate = PatchGuardGate(mirror=repo).inspect(problem, patch)
            reason = "gate: " + (gate.reason or "no reason given")
            if gate.verdict is Verdict.ERROR:
                return NOT_RUN, reason
            if not gate.ok:
                # It applies to the mirror, so a gate that says otherwise failed itself.
                failed = check.returncode == 0 and "does not apply" in reason
                return NOT_RUN if failed else REJECTED, reason
            if check.returncode or _apply(root, patch).returncode:
                return NOT_RUN, "git apply failed"
        return _bench(problem, root)


def replay(problem: ProblemSpec, repo: Path, patch: str) -> Result:
    try:
        first = _run(problem, repo, patch)
        if first[0] != REJECTED or not first[1].startswith("exit "):
            return first
        # A full disk or a killed process fails the driver with the same exit codes.
        base = _run(problem, repo, None)
        if base[0] != SURVIVES:
            return NOT_RUN, f"the unpatched base fails too: {base[1]}"
        again = _run(problem, repo, patch)
        if again[0] != REJECTED or again[1].split(":")[0] != first[1].split(":")[0]:
            return NOT_RUN, f"failure did not repeat, first {first[1]}; then {again[1]}"
        return first
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return NOT_RUN, f"{type(exc).__name__}: {exc}"


def _line(text: str, limit: int = 600) -> str:
    """Tool output may come from the patch, so keep it on one line and printable."""
    flat = "".join(c if c.isprintable() else "?" for c in " ".join(text.split()))
    return flat if len(flat) <= limit else flat[:limit] + "..."


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("repo", type=Path, help="full FlashProve clone that has the pinned commit")
    parser.add_argument("patches", type=Path, nargs="+", help="unified diff files")
    parser.add_argument("--problem", choices=(fp2.FP2_INDEX, fp2.FP2_FAST), default=fp2.FP2_INDEX)
    args = parser.parse_args(argv)
    problem = build_fp2_problem(args.problem, base_sha=fp2.BASE_SHA)
    print(f"{problem.problem_id} at {problem.base_sha}", file=sys.stderr)
    verdicts: set[str] = set()
    for path in args.patches:
        try:
            patch = path.read_bytes().decode()
        except (OSError, ValueError) as exc:
            verdict, reason = NOT_RUN, f"unreadable patch: {type(exc).__name__}"
        else:
            verdict, reason = replay(problem, args.repo, patch)
        verdicts.add(verdict)
        print(f"{_line(str(path))}: {verdict} ({_line(reason)})", flush=True)
    return 2 if NOT_RUN in verdicts else int(verdicts != {SURVIVES})


if __name__ == "__main__":
    sys.exit(main())
