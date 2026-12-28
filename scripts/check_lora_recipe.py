#!/usr/bin/env python3
"""Check the Loop 2 LoRA experiment before any GPU spend and write its lock. Offline only.

    python3 -B scripts/run_loop2_gym_sweep.py --teacher <model> --out-dir <new> \\
        --include-held-out --held-out-out-dir <other> --max-budget-usd 1 --max-episodes 1 \\
        --pack cpu-perf-regression-v1 --pack oss-ticket-pack-v1 --pack algo-opt-pack-v1 \\
        --pack rust-perf-pack-v1 --dry-run-plan > registry.json
    python3 -B scripts/check_lora_recipe.py --recipe recipe.json --ablation-dir ablation \\
        --export-dir export --held-out-registry registry.json --out lora_experiment_lock.json

The recipe needs trainer_sha256 for scripts/train_gym_lora.py and gym_chat_sha256 for
src/swarmlab/rlvr/gym_chat.py. These bind code, not the tokenizer directory. Pass the
sweep manifest's config.student_tokenizer_sha256 to the trainer to pin the tokenizer.
The recipe is compared with the plan that scripts/train_gym_lora.py computes for this
ablation, and the registry with the pack files in this checkout, which must be trusted. The
registry must name all four packs, also when the ablation uses fewer. The
trainer does not read the lock: before launch, compare the fields its --dry-run-plan output
shares with training_plan. A live run starts training as soon as it has written plan.json.
See swarmlab.rlvr.lora_recipe_lock for the formats and for what the checks cannot show.

Exit codes. A nonzero code does not mean that there is no lock: 1 and 4 leave one in place.

- 0: READY_FOR_GPU_GO, lock written. This does not authorize spending
- 1: NO_GO, lock written with the reasons
- 2: refused argument, file or output path, no lock written
- 3: missing evidence, such as no held-out registry or an empty one, no lock written
- 4: lock written, READY or NO_GO, but a later cleanup, directory sync or close failed, so it
  may not survive a crash. Read its verdict; a retry will not replace it. A failed cleanup
  can leave a hidden .tmp file beside the lock
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# Importing the trainer loads no GPU library: only a live run does.
import run_loop2_gym_sweep as sweep
import train_gym_lora
from swarmlab.contracts.harness_policy import read_regular_file
from swarmlab.rlvr import lora_recipe_lock as lrl

MAX_SOURCE_BYTES = 1 << 20


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        """The default message repeats arguments, which may hold terminal escapes."""
        self.exit(2, "REFUSED: invalid arguments, see --help\n")


def pack_tasks() -> list[lrl.Task]:
    """Derive the authoritative registry from the pack files, through the sweep's own loaders."""
    packs = tuple(sweep.PACKS)
    try:
        tasks = sweep.load_tasks(packs) + sweep.load_tasks(packs, "held_out", allow_held_out=True)
        return [
            lrl.Task(
                problem_id=task.problem_id,
                split=task.split,
                never_train=task.split != "train",
                prompt_sha256=sweep.digest(task.prompt),
            )
            for task in tasks
        ]
    except (ValueError, KeyError, TypeError, OSError):
        raise lrl.Refused("task packs could not be verified") from None


def trainer() -> lrl.Trainer:
    def source_digest(filename: str) -> str:
        source = read_regular_file(Path(filename).resolve(), max_bytes=MAX_SOURCE_BYTES)
        return hashlib.sha256(source).hexdigest()

    try:
        return lrl.Trainer(
            sha256=source_digest(train_gym_lora.__file__),
            gym_chat_sha256=source_digest(train_gym_lora.gym_chat.__file__),
            plan=train_gym_lora.plan,
        )
    except (ValueError, OSError):
        raise lrl.Refused("trainer source could not be read") from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = Parser(
        prog="check_lora_recipe.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--ablation-dir", required=True, type=Path, help="build-ablation output")
    parser.add_argument("--export-dir", required=True, type=Path, help="export_gym_sft output")
    parser.add_argument("--held-out-registry", type=Path, help="Omitting it is refused, exit 3")
    parser.add_argument("--out", required=True, type=Path, help="New lock file")
    args = parser.parse_args(argv)
    try:
        lock = lrl.build_lock(
            recipe_path=args.recipe,
            ablation_dir=args.ablation_dir,
            export_dir=args.export_dir,
            registry_path=args.held_out_registry,
            trainer=trainer(),
            tasks=pack_tasks(),
        )
        lrl.write_lock(args.out, lock)
    except lrl.PublishUncertain as exc:
        print(f"UNCERTAIN: {exc}", file=sys.stderr)
        return 4
    except lrl.MissingEvidence as exc:
        print(f"MISSING_EVIDENCE: {exc}", file=sys.stderr)
        return 3
    except lrl.Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"REFUSED: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(json.dumps({k: lock[k] for k in ("verdict", "findings", "sha256")}, sort_keys=True))
    return int(lock["verdict"] != lrl.READY)


if __name__ == "__main__":
    raise SystemExit(main())
