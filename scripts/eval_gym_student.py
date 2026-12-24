"""Score jailed Witness JSONL: manifest_sha256, arm, seed (A=0, B/C/D=1..3),
task_id (pack:task), sample (0..31), passed (boolean), optional receipt_id.
Receipt signatures must be independently checked before publishing a claim.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr.distill import read_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path)
    group.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        gym = g.preflight(args.manifest)
        rows: list[g.Row] = (
            [
                dict(manifest_sha256=gym.sha, arm=a, seed=s, task_id=t, sample=i, passed=i < n)
                for a, n in zip("ABCD", (11, 12, 14, 20), strict=True)
                for s in ((0,) if a == "A" else g.SEEDS)
                for t in gym.tasks
                for i in range(32)
            ]
            if args.dry_run
            else read_rows(args.predictions)
        )
        report = g.evaluate(gym, rows)
        report["synthetic"] = args.dry_run
        label = "SYNTHETIC " if args.dry_run else ""
        md = [
            f"# {label}{report['verdict']}: {report['claim']}",
            f"Manifest: `{gym.sha}`",
            "Witness signatures not checked here.",
        ]
        for a, c in report["D_vs"].items():
            md.append(f"- D vs {a}: {c['lift']:+.2%}, p={c['p']}")
        args.out.mkdir(parents=True)
        text = g.canonical(report)
        (args.out / "report.json").write_text(text + "\n")
        (args.out / "report.md").write_text("\n".join(md) + "\n")
        print(text)
        return int(report["verdict"] != "PASS")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
