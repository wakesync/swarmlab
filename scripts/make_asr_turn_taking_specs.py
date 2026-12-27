"""Write pinned FleetRunner ProblemSpec files for asr-turn-taking-pack-v1.

Default in-repo mode: pipeline smoke only until the pack is decoupled from the swarmlab repo:
agents with a full checkout can read the reference policies.

By default one train task per family, including the joint policy. Each file is one
``--problem`` argument of ``swarmlab.cluster.fleet_runner``. Held-out tasks are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.adapters import asr_standalone
from swarmlab.adapters import asr_turn_taking_pack as pack

ROOT = Path(__file__).resolve().parents[1]


def check_base(repo: Path, base_sha: str) -> None:
    """The pinned commit must exist and hold exactly the pack these specs describe."""

    def git(*args: str) -> bytes:
        done = subprocess.run(("git", "-C", str(repo), *args), capture_output=True, check=False)
        if done.returncode:
            raise ValueError(f"{base_sha} is not a commit in --repo that contains the pack")
        return done.stdout

    if git("rev-parse", "--verify", f"{base_sha}^{{commit}}").decode().strip() != base_sha:
        raise ValueError("--base-sha must be a full commit SHA")
    lock = pack.render_asr_turn_taking_lock().encode()
    expected = {**pack.FILE_SHA256, "lock.json": hashlib.sha256(lock).hexdigest()}
    for name, digest in expected.items():
        blob = git("show", f"{base_sha}:problems/{pack.PACK_ID}/{name}")
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"{name} at --base-sha differs from this checkout's pinned pack")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--base-sha", required=True, help="Full commit SHA the workers check out.")
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for the specs.")
    parser.add_argument(
        "--task",
        action="append",
        help="Train task id (repeatable; default: the first train task of every family).",
    )
    parser.add_argument("--replay-seeds", nargs=2, type=int, default=pack.DEFAULT_REPLAY_SEEDS)
    parser.add_argument(
        "--standalone", action="store_true", help="Require the train-only export in --repo."
    )
    parser.add_argument("--repo-url")
    parser.add_argument("--repo", type=Path, default=ROOT, help="Local checkout with --base-sha.")
    args = parser.parse_args(argv)
    try:
        if args.standalone:
            if not args.repo_url or args.repo_url == pack.DEFAULT_REPO_URL:
                raise ValueError("supply the standalone --repo-url")
            asr_standalone.verify_standalone(args.repo, args.base_sha)
            build = asr_standalone.build_problem
        else:
            check_base(args.repo, args.base_sha)
            build = pack.build_asr_turn_taking_problem
        specs = [
            build(
                task_id=task_id,
                base_sha=args.base_sha,
                repo_url=pack.DEFAULT_REPO_URL if args.repo_url is None else args.repo_url,
                replay_seeds=(args.replay_seeds[0], args.replay_seeds[1]),
            )
            for task_id in dict.fromkeys(args.task or [f"train_{f}_0" for f in pack.FAMILIES])
        ]
        args.out_dir.mkdir(parents=True)
        for spec in specs:
            path = args.out_dir / f"{spec.problem_id}.json"
            text = json.dumps(spec.model_dump(mode="json"), indent=2, sort_keys=True)
            path.write_text(text + "\n", encoding="utf-8")
            print(path)
            if args.standalone:
                print(f"{spec.problem_id} --hostile-cmd '{asr_standalone.hostile_command(spec)}'")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
