"""Generate a synthetic receipt or retarget a saved controlled experiment."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.contracts.models import MetricDirection
from swarmlab.rsi.controlled_ab import (
    Design,
    Event,
    Pack,
    Trace,
    canonical,
    digest,
    emit,
    load,
    run,
    summarize,
)


def demo() -> Trace:
    pack = Pack(problem="demo", witness="synthetic-v1", content_sha256=digest("demo"))
    design = Design(
        problem_pack=pack,
        pack_lock_sha256=digest(pack.model_dump()),
        arm_x="fast",
        arm_y="slow",
        seeds=tuple(range(6)),
        baseline=0.0,
        max_cost_usd=4.0,
        max_wall_seconds=4.0,
        max_tokens=40,
        max_witness_calls=4,
    )

    def execute(d: Design, s: int, a: str) -> list[Event]:
        return [
            Event(
                seed=s,
                arm=a,
                pack_lock_sha256=d.pack_lock_sha256,
                step=i,
                cost_usd=i,
                tokens=i * 10,
                witness_calls=i,
                wall_seconds=i,
                verified_score=float(i >= (1 if a == d.arm_x else 2)),
                verified=True,
                receipt_id=f"{s}:{a}:{i}",
            )
            for i in (1, 2)
        ]

    return run(design, execute)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in ("demo-verify", "summarize"):
        sub = commands.add_parser(name)
        sub.add_argument("--json", action="store_true")
        replay = name == "summarize"
        sub.add_argument("--out-dir", type=Path, required=replay)
        if replay:
            sub.add_argument(
                "--trace", type=Path, required=True, help="Saved experiment_receipt.json"
            )
            sub.add_argument("--target", type=float, required=True)
            sub.add_argument("--direction", choices=["minimize", "maximize"], required=True)
        else:
            sub.set_defaults(target=1.0, direction="maximize")
    args = parser.parse_args()
    try:
        trace = demo() if args.command == "demo-verify" else load(args.trace)
        receipt = summarize(trace, args.target, MetricDirection(args.direction))
        if args.out_dir:
            emit(args.out_dir, receipt)
    except (OSError, ValueError, TypeError, OverflowError):
        parser.error("invalid experiment or unavailable output")
    print(canonical(receipt) if args.json else receipt["receipt_digest"])


if __name__ == "__main__":
    main()
