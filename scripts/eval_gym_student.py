"""Score jailed Witness JSONL: manifest_sha256, arm, seed (A=0, B/C/D=1..3),
task_id (pack:task), sample (0..31), passed (boolean), optional receipt_id.
Receipt signatures must be independently checked before publishing a claim.

Without --heldout-bundle the ablation must hold the eight-task, two-pack set. With it,
the ablation must hold all 24 tasks of that bundle, and the repo and harness splits are
scored separately. One predictions file covers both splits.

Exit codes: 0 PASS (in both splits for a bundle), 1 not PASS, 2 refused or invalid.
"""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr.distill import read_rows


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse messages quote the arguments, which may hold control characters.
        self.exit(2, "Invalid arguments. Run with --help for usage.\n")


def _reason(exc: Exception) -> str:
    """Describe a failure without quoting a path or input content."""
    if isinstance(exc, FileExistsError):
        return "output already exists"
    if isinstance(exc, OSError):
        return "cannot read an input or write the output"
    # Subclasses are JSON and Unicode decoding errors. Plain ones hold fixed text.
    if type(exc) is ValueError and str(exc).isprintable():
        return str(exc)
    return "malformed input"


def _lines(result: g.Row) -> list[str]:
    return [f"- D vs {a}: {c['lift']:+.2%}, p={c['p']}" for a, c in result["D_vs"].items()]


def main() -> int:
    parser = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--heldout-bundle", type=Path, help="Directory from build_gym_heldout_splits.py"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path)
    group.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        gym = g.preflight(args.manifest, args.heldout_bundle)
        rows: list[g.Row] = (
            [
                dict(manifest_sha256=gym.sha, arm=a, seed=s, task_id=t, sample=i, passed=i < n)
                for a, n in zip("ABCD", (11, 12, 14, 20), strict=True)
                for s in ((0,) if a == "A" else g.SEEDS)
                for t in gym.tasks
                for i in range(g.SAMPLES)
            ]
            if args.dry_run
            else read_rows(args.predictions)
        )
        label = "SYNTHETIC " if args.dry_run else ""
        notes = [f"Manifest: `{gym.sha}`", "Witness signatures not checked here."]
        if gym.splits is None:
            report = g.evaluate(gym, rows)
            results = [report]
            md = [f"# {label}{report['verdict']}: {report['claim']}", *notes, *_lines(report)]
        else:
            report = g.evaluate_splits(gym, rows)
            splits: dict[str, g.Row] = report["splits"]
            results = list(splits.values())
            md = [
                f"# {label}Held-out splits, scored separately",
                *notes,
                f"Held-out bundle: `{gym.heldout_sha}`",
            ]
            for split, result in splits.items():
                head = f"## {split}: {result['verdict']}: {result['claim']}"
                md += ["", head, f"Tasks: {len(result['tasks'])}", *_lines(result)]
        report["synthetic"] = args.dry_run
        args.out.mkdir(parents=True)
        text = g.canonical(report)
        (args.out / "report.json").write_text(text + "\n")
        (args.out / "report.md").write_text("\n".join(md) + "\n")
        print(text)
        return int(any(result["verdict"] != "PASS" for result in results))
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OSError) as exc:
        parser.exit(2, f"Error: {_reason(exc)}.\n")


if __name__ == "__main__":
    raise SystemExit(main())
