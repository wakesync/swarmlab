"""Replay FP2 patches against the pinned FlashProve base, one verdict line per patch.

    PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/replay_fp2_patches.py FLASHPROVE_REPO PATCH...

WARNING: this builds and runs the code in each patch without a sandbox. Run it only inside an
isolated Witness or a disposable VM. The verifier's tools (python3 with numpy, rustup with the
pinned toolchain, make, g++) are looked up in the caller's PATH and RUSTUP_HOME.

FLASHPROVE_REPO must be a full clone. The gate cannot read the pinned commit from a shallow one.

Verdicts:
  survives        one run of the pack's verifier command exited 0 with valid output. That is one
                  sampled pass, not proof: the bench draws random probes, so a bad patch can pass
                  once. Repeat the replay several times before relying on it.
  rejected        the gate refused the patch, without running it. Or two patched runs, with a
                  passing run of the unpatched base in between, both ended with a message of the
                  driver that this script recognizes as proof of a wrong answer, of the same kind:
                  a false accept, a missed proof of work, a different output or a different
                  refusal. A refusal that may be a cut piece of the correct one is not proof.
  does not apply  `git apply --check` refuses the patch on the pinned base (exit code 1)
  could not run   everything else, even if it repeats: missing tools, compile errors, timeouts,
                  full disks, killed processes, refused valid proofs, invalid output, a failing
                  base, messages that are not recognized. This neither clears the patch nor
                  proves it bad, so read the reason.

Shown text is redacted on a best effort basis, so check it before sharing. A suspected credential
blanks the whole reason or path.

Exit code: 0 if all survive, 1 if any is rejected or does not apply, 2 if any could not run.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import ProblemSpec, Verdict, fp2
from swarmlab.harness._secret_guard import redact_secrets
from swarmlab.sandbox.flashprove_mirror import build_narrow_mirror, fp2_budget
from swarmlab.sandbox.local import LocalProcessBackend
from swarmlab.sandbox.protocol import ExecutionRequest

SURVIVES = "survives"
REJECTED = "rejected"
NO_APPLY = "does not apply"
NOT_RUN = "could not run"
# What the pinned driver says, with exit 4, when the candidate itself gave a wrong answer. It
# uses that code and some of these words for killed processes and broken scratch files too, so a
# candidate's return code, where shown, must be one that accepts a toy proof.
ACCEPT_CODES = {fp2.FP2_INDEX: ("0",), fp2.FP2_FAST: ("4", "5")}
QUOTED = r"""(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""  # as repr() prints a string
EVIDENCE = (
    ("false accept", r"accepted .+"),
    (
        "false accept",
        r"candidate accepted or failed to refuse .+ \((oracle rc=1, )?candidate rc=(?P<rc>-?\d+)\)",
    ),
    ("false accept", r"candidate accepted fresh invalid proof \S+ \(rc=(?P<rc>-?\d+)\)"),
    ("false accept", r"candidate fv failed/diverged on invalid proof \S+ \(rc=(?P<rc>-?\d+)\)"),
    ("missed proof of work", rf"candidate missed the proof of work in .+: (?P<said>{QUOTED})"),
    ("different output", r"candidate (verifier output|fv hold) diverged from base oracle"),
    ("different output", r"candidate output diverged from base oracle on \S+"),
    ("different output", r"candidate fv diverged on \S+"),
    (
        "different refusal",
        rf"candidate refusal diverged on .+ \(oracle=(?P<oracle>{QUOTED}), candidate=(?P<said>{QUOTED})\)",
    ),
)
# How each verifier refuses, and its reason for a bad proof of work. The indexer exits with 1 even
# if its line was cut short by a full disk. fv names the place last, so its line shows its end.
REFUSALS = {
    fp2.FP2_INDEX: (r"NO: line \d+ \(\w+, [^()]*\): (?P<why>.+)", "the proof of work fails"),
    fp2.FP2_FAST: (r"NO: (?P<why>.+) \(\S+\.rs:\d+:\d+\)", "a proof of work fails"),
}
# fv reports every panic as a refusal, also one that a failed system call caused.
SYSTEM_ERROR = re.compile(r"`Err` value|\bOs \{|os error")


class Result(NamedTuple):
    verdict: str
    reason: str
    # The kind of wrong answer, only for a rejection by the bench.
    kind: str = ""


def _unquote(quoted: str) -> str | None:
    """The string that repr() printed as ``quoted``, or ``None`` if it cannot have printed it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # for unknown escapes
            text = ast.literal_eval(quoted)
    except (SyntaxError, ValueError):
        return None
    return text if repr(text) == quoted else None


def _refuses_otherwise(problem_id: str, said: str, oracle: str | None) -> bool:
    """Whether a refusal differs from the right one, and is not just a piece of it.

    A line that was cut short is a prefix of the whole line.
    """
    form, work = REFUSALS[problem_id]
    line = _unquote(said)
    match = re.fullmatch(form, line or "")
    if line is None or match is None:
        return False
    if oracle is None:
        return not work.startswith(match["why"])
    # The oracle's line may be the one that was cut. The candidate's has its end.
    right = _unquote(oracle)
    return right is not None and not line.startswith(right)


def _wrong_answer(problem_id: str, returncode: int, stderr: str) -> str:
    """The kind of wrong answer that the driver's only line of output proves, or ``""``."""
    text = stderr.strip()
    if returncode != 4 or SYSTEM_ERROR.search(text):
        return ""
    for kind, pattern in EVIDENCE:
        if match := re.fullmatch("REJECTED_VACUOUS: " + pattern, text):
            found = match.groupdict()
            if "rc" in found and found["rc"] not in ACCEPT_CODES[problem_id]:
                return ""
            if "said" in found and not _refuses_otherwise(
                problem_id, found["said"], found.get("oracle")
            ):
                return ""
            return kind
    return ""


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
        cause = "timed out" if out.timed_out else "output truncated"
        return Result(NOT_RUN, "verifier " + cause)
    if out.returncode:
        reason = f"exit {out.returncode}: {out.stderr}"
        kind = _wrong_answer(problem.problem_id, out.returncode, out.stderr)
        return Result(REJECTED, f"{kind}, {reason}", kind) if kind else Result(NOT_RUN, reason)
    if fp2.fp2_invalid_output(problem.problem_id, out.stdout, command=spec.command):
        # Only the frozen driver writes this, and it reports a wrong answer by a nonzero exit.
        return Result(NOT_RUN, "exit 0 with invalid output")
    return Result(SURVIVES, "exit 0")


def _run(problem: ProblemSpec, repo: Path, patch: str | None) -> Result:
    """One run on a fresh mirror. ``None`` runs the unpatched base."""
    with tempfile.TemporaryDirectory(prefix="fp2-replay-") as tmp:
        root = Path(tmp) / "work"
        _stage(problem, repo, root)
        if patch is not None:
            check = _apply(root, patch, "--check")
            if check.returncode == 1:
                return Result(NO_APPLY, check.stderr.decode(errors="replace"))
            gate = PatchGuardGate(mirror=repo).inspect(problem, patch)
            reason = "gate: " + (gate.reason or "no reason given")
            if gate.verdict is Verdict.ERROR:
                return Result(NOT_RUN, reason)
            if not gate.ok:
                # It applies to the mirror, so a gate that says otherwise failed itself.
                failed = check.returncode == 0 and "does not apply" in reason
                return Result(NOT_RUN if failed else REJECTED, reason)
            if check.returncode or _apply(root, patch).returncode:
                return Result(NOT_RUN, "git apply failed")
        return _bench(problem, root)


def replay(problem: ProblemSpec, repo: Path, patch: str) -> Result:
    try:
        first = _run(problem, repo, patch)
        if not first.kind:
            return first
        base = _run(problem, repo, None)
        if base.verdict != SURVIVES:
            return Result(NOT_RUN, f"the unpatched base fails too: {base.reason}")
        again = _run(problem, repo, patch)
        if again.kind != first.kind:
            return Result(
                NOT_RUN, f"failure did not repeat, first {first.reason}; then {again.reason}"
            )
        return first
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return Result(NOT_RUN, f"{type(exc).__name__}: {exc}")


def _line(text: str, limit: int = 600) -> str:
    """Tool output may come from the patch: redact it, then keep it short and on one line."""
    flat = " ".join(redact_secrets(text).split())
    # Again, because joined lines can form a new match.
    flat = redact_secrets("".join(c if c.isprintable() else "?" for c in flat))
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
            result = Result(NOT_RUN, f"unreadable patch: {type(exc).__name__}")
        else:
            result = replay(problem, args.repo, patch)
        verdicts.add(result.verdict)
        print(f"{_line(str(path))}: {result.verdict} ({_line(result.reason)})", flush=True)
    return 2 if NOT_RUN in verdicts else int(verdicts != {SURVIVES})


if __name__ == "__main__":
    sys.exit(main())
