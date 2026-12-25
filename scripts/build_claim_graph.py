#!/usr/bin/env python3
"""Build a signed claim graph and living baseline from offline JSON files.

    python3 -B scripts/build_claim_graph.py --claims claims.json --evidence evidence.json \\
        --sources sources.json --sources-sha256 HEX --signing-seed-file seed --output new-dir

Writes claim_graph.json and BASELINE.md together into a new directory with mode 0700. An existing
path is never replaced. The input formats are described in src/swarmlab/telemetry/claim_graph.py;
nothing in this repository writes them. claim_graph.json is not the SRPS v0.1 file of that name.

Exit codes:
    0  VALID: every rule holds, the sources file matches its pin, and the baseline is signed.
       Claims may still be reopened by a retraction; their number is printed.
    1  REFUSED: a rule is broken. This wins over missing data.
    2  INCOMPLETE: no rule is known to be broken, but a file, the pin of the sources file or a
       usable signing key is missing. The baseline is not signed.
    4  bad arguments, or the reports could not be written

VALID does not mean that a claim is true. Tiers, certainty, human_effect of a claim and
human_subjects of a source are statements by the submitter. Quotes, receipts and recomputations are
not opened, and whether a resolution is sound and relevant is not checked. Retractions are known only
from the sources file and the parent. A parent is used only if its file digest and its signature
match the given pins and its own rows keep every rule. What it says about earlier baselines rests on
trust in its signer. A source ID always names the same work. Locators are compared as text, so write
each DOI in one form: the same letter case, and either doi: or one resolver address.

Every free-text field needs a visible character, including reasons, notices and locators. Joiners,
blank fillers or combining marks alone are refused. What the text says is not checked. The same rule
applies to a parent and to the earlier locators it lists: an older signed baseline that breaks it is
refused with PARENT_NOT_A_BASELINE, although its signature stays valid. In that case correct the text
in the inputs and build a new first baseline without --parent. It has no history, so the sources file
must list every known retraction again.

Two kinds of digest: --sources-sha256 is taken over the raw bytes of the sources file. You supply it
from where you got the file, to show that it is the list of retractions you meant. The digests under
input_content_sha256 in claim_graph.json are computed here over the checked rows in ID order. They
show which content was used, stay the same when rows are reordered, and do not match sha256sum of a
file.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.telemetry.claim_graph import EXIT, ClaimGraphError, ParentPin, build, publish


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse repeats input in its messages.
        self.exit(4, "Invalid arguments. See --help.\n")


def _hex64(text: str) -> str:
    if not re.fullmatch("[0-9a-fA-F]{64}", text):
        raise ValueError
    return text.lower()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(
        prog="build_claim_graph",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--claims", type=Path, required=True, metavar="FILE")
    parser.add_argument(
        "--evidence", type=Path, required=True, metavar="FILE", help="edges and resolutions"
    )
    parser.add_argument(
        "--sources", type=Path, required=True, metavar="FILE", help="sources and retractions"
    )
    parser.add_argument(
        "--sources-sha256", type=_hex64, metavar="HEX", help="SHA-256 of the sources file"
    )
    parser.add_argument(
        "--parent", type=Path, metavar="FILE", help="claim_graph.json of the previous baseline"
    )
    parser.add_argument(
        "--parent-sha256", type=_hex64, metavar="HEX", help="required with --parent"
    )
    parser.add_argument(
        "--parent-pubkey-hex", type=_hex64, metavar="HEX", help="required with --parent"
    )
    parser.add_argument(
        "--signing-seed-file",
        type=Path,
        metavar="FILE",
        help="Ed25519 seed, 32 bytes or 64 hex characters, accessible only to you (mode 0600)",
    )
    parser.add_argument("--output", type=Path, required=True, metavar="DIR", help="new directory")
    args = parser.parse_args(argv)
    pins = (args.parent, args.parent_sha256, args.parent_pubkey_hex)
    if None in pins and any(pin is not None for pin in pins):
        parser.error("incomplete parent")
    parent = None
    if args.parent is not None:
        parent = ParentPin(args.parent, args.parent_sha256, bytes.fromhex(args.parent_pubkey_hex))
    try:
        report = build(
            args.claims,
            args.evidence,
            args.sources,
            sources_sha256=args.sources_sha256,
            parent=parent,
            signing_seed=args.signing_seed_file,
        )
        publish(report, args.output)
    except ClaimGraphError as exc:
        print(f"Not completed: {exc}.", file=sys.stderr)
        return 4
    print(report.verdict)
    for code in sorted({finding["code"] for finding in report.document["findings"]}):
        print(code)
    graph = report.document["graph"]
    if graph is not None:
        print(f"claims reopened by retraction: {graph['counts']['reopened_by_retraction']}")
    return EXIT[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
