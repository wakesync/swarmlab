"""Frozen FP2 negative control. Only exit 42 attests that the benchmark refused the mutant.

Runs in a disposable Witness checkout of the pinned FP2 mirror with the candidate
patch applied. It copies the checkout, replaces every file that the profile lets a
candidate edit with frozen source plus one known false accept, then runs the frozen
benchmark on the copy. No candidate code is built or run, so the candidate cannot
influence the verdict. scripts/make_fp2_hostile_command.py renders this file as the
plain command whose digest swarmlab.contracts.fp2 pins.
"""

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Literal

# The benchmark prints this only after the mutant verified the honest proofs and
# then answered an altered proof that the sealed oracle refuses. The exit code at the
# end separates a real acceptance of a toy proof from a crash.
CAUGHT = "REJECTED_VACUOUS: candidate accepted or failed to refuse "
MISSED_POW = "REJECTED_VACUOUS: candidate missed the proof of work in "
MUTANTS: dict[str, tuple[str, ...]] = {
    "proved-fast": ("panic-rc4", "panic-rc5"),
    "verifier-indexer": ("merkle", "pow"),
}


def swap(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError("mutation anchor drifted")
    path.write_text(text.replace(old, new), encoding="utf-8")


def mutate(root: Path, profile: str, mutant: str) -> None:
    if profile == "proved-fast":
        # The proved sources stand in for fast/. Every panic, so every refusal, reports YES.
        for name in ("par", "simd", "simd_clmul"):
            dst = root / f"proved/fast/{name}.rs"
            dst.unlink(missing_ok=True)
            shutil.copyfile(root / f"proved/src/{name}.rs", dst)
        heap = root / "proved/fast/heap.rs"
        heap.unlink(missing_ok=True)
        heap.write_text("", encoding="utf-8")
        exit_code = 4 if mutant == "panic-rc4" else 5
        anchor = "    let mut out = Vec::with_capacity(n);\n"
        hook = (
            "    static ONCE: std::sync::Once = std::sync::Once::new();\n"
            "    ONCE.call_once(|| std::panic::set_hook(Box::new(|_| {\n"
            '        println!("YES: mutant");\n'
            f"        std::process::exit({exit_code});\n"
            "    })));\n"
        )
        swap(root / "proved/fast/par.rs", anchor, hook + anchor)
        return
    # The base verifier, with one cryptographic check removed.
    shutil.rmtree(root / "verifier/src")
    with tarfile.open(root / "scripts/fp2_base_verifier_src.tar.xz", "r:xz") as tar:
        tar.extractall(root, filter="data")
    if mutant == "merkle":
        swap(
            root / "verifier/src/commitments.rs",
            'ensure!(leads(), "the opened columns do not lead to the root")',
            "{ let _ = leads(); }",
        )
        return
    swap(
        root / "verifier/src/transcript.rs",
        "            ensure!(\n"
        "                is_blind() || v <= last && passes(v) || v == last && !(0..last).any(passes),\n"
        '                "the proof of work fails"\n'
        "            );",
        "            let _ = (v, last, passes);",
    )


def caught(profile: str, mutant: str, done: subprocess.CompletedProcess[str]) -> bool:
    reason = done.stderr.removesuffix("\n")
    if done.returncode != 4 or done.stdout or "\n" in reason:
        return False
    if mutant == "pow":
        return reason.startswith(MISSED_POW) or (
            reason.startswith(CAUGHT) and reason.endswith("candidate rc=0)")
        )
    expected_rc = 4 if mutant == "panic-rc4" else 5 if mutant == "panic-rc5" else 0
    return reason.startswith(CAUGHT) and reason.endswith(f"candidate rc={expected_rc})")


def check(profile: str, mutant: str, scratch: Path) -> Literal["REJECT", "ACCEPT"] | None:
    root = scratch / "mutant"
    shutil.copytree(Path.cwd(), root, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    mutate(root, profile, mutant)
    command = [sys.executable, "-B", "scripts/bench_fp2_verifier.py", "--profile", profile]
    done = subprocess.run(
        [*command, "--reps", "1", "--warmup", "0", "--json"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if caught(profile, mutant, done):
        return "REJECT"
    if done.returncode == 0 and done.stdout and not done.stderr:
        return "ACCEPT"
    print(f"no verdict (exit {done.returncode}): {done.stderr[-2000:]}", file=sys.stderr)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--swarmlab-hostile-v1", action="store_true", required=True)
    parser.add_argument("--profile", required=True, choices=tuple(MUTANTS))
    parser.add_argument("--mutant", default=None)
    args = parser.parse_args()
    mutant = MUTANTS[args.profile][0] if args.mutant is None else args.mutant
    if mutant not in MUTANTS[args.profile]:
        parser.error(f"invalid --mutant {mutant!r} for {args.profile}")
    with tempfile.TemporaryDirectory() as tmp:
        verdict = check(args.profile, mutant, Path(tmp).resolve())
    if verdict is None:
        sys.exit(2)
    print(f"SWARMLAB-HOSTILE-V1 {verdict}", flush=True)
    sys.exit(42 if verdict == "REJECT" else 0)
