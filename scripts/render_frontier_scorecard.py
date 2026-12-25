"""Render an external-safe scorecard for the three Phase 2 Yukon frontier packs.

Writes scorecard.json, SCORECARD.md, scorecard.svg and scorecard_manifest.json to a new
directory. The input layout is described in swarmlab.telemetry.frontier_scorecard. Works
offline and never submits anything.

Exit codes:
  0  PUBLISHABLE: bundle written, all evidence checked
  1  REFUSED: tampering, a provenance failure, a wrong total or unsafe output, nothing written
  2  INCOMPLETE: bundle written, but required receipts are missing
  4  invalid arguments, unusable input, or output not written
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.adapters import yukon_commit_golf, yukon_consensus_fast, yukon_proximity_prize
from swarmlab.adapters.flashprove2 import FP2_PACKS, build_fp2_problem
from swarmlab.adapters.frontier_eval_harness import verify_frontier_packs
from swarmlab.telemetry.frontier_scorecard import PACK_IDS, Pins, TrackPin, publish_scorecard
from swarmlab.telemetry.phase1_packager import EXIT_INPUT, PackagerError

ROOT = Path(__file__).resolve().parents[1]
MAX_PRINTED = 50


def trusted_pins() -> Pins:
    """Take every pin from this checkout, after checking its packs against their locks."""
    registry = verify_frontier_packs(ROOT)
    tracks: list[TrackPin] = []
    for pack_id in PACK_IDS:
        pack = registry.get_pack(pack_id)
        for info in pack.tracks:
            name, size, cycles = info.track_or_task, None, None
            if pack_id == yukon_commit_golf.PACK_ID:
                problem = yukon_commit_golf.build_yukon_commit_golf_problem(name)
                golf = yukon_commit_golf.get_track(name)
                size, cycles = golf.baseline_proof_bytes, golf.baseline_prover_cycles
            elif pack_id == yukon_proximity_prize.PACK_ID:
                problem = yukon_proximity_prize.build_yukon_proximity_prize_problem(name)
            else:
                problem = yukon_consensus_fast.build_yukon_consensus_fast_problem()
            required = name == pack.default_track
            tracks.append(TrackPin(pack_id, name, problem, required, size, cycles))
    return Pins(
        registry=registry.to_manifest_dict(),
        tracks=tuple(tracks),
        fp2={problem_id: build_fp2_problem(problem_id) for problem_id in FP2_PACKS},
    )


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse messages quote the arguments, which may hold paths.
        self.exit(EXIT_INPUT, "Invalid arguments. Run with --help for usage.\n")


def main() -> int:
    parser = _Parser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        action="append",
        required=True,
        help="Evaluation artifact directory (repeatable)",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        default=[],
        metavar="64HEX",
        help="Trusted Witness Ed25519 key (repeatable). Without one, signed work is refused.",
    )
    parser.add_argument(
        "--all-tracks",
        action="store_true",
        help="Require all 11 tracks instead of the default track of each pack",
    )
    args = parser.parse_args()
    try:
        pins = trusted_pins()
    except (ValueError, OSError):
        print("Not rendered: the local problem packs fail their lock checks.", file=sys.stderr)
        return EXIT_INPUT
    try:
        card = publish_scorecard(
            args.bundle, args.out, pins, args.witness_pubkey, all_tracks=args.all_tracks
        )
    except PackagerError as exc:
        print(f"Not rendered: {exc}.", file=sys.stderr)
        return exc.exit_code
    # Findings hold only pinned names, numbers and fixed codes, never input text.
    for item in (*card.findings, *card.missing)[:MAX_PRINTED]:
        print(f"{item.where}: {item.code}", file=sys.stderr)
    counts = {"findings": len(card.findings), "missing": len(card.missing)}
    print(json.dumps({"verdict": card.verdict, **counts}))
    return card.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
