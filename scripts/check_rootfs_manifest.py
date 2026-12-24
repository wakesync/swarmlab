#!/usr/bin/env python3
"""Check a Firecracker guest manifest and its files against trusted pins. Offline.

    python3 -B scripts/check_rootfs_manifest.py --manifest manifest.json \\
        --pins trusted/pins.json --artifacts images/ --out receipts/

No VM is started or observed. SECURITY_ACCEPTED means that the manifest and files meet the
policy. It is not security_acceptance on a Witness receipt and must not be used to set it.
Get the pins from a source you trust, never from the manifest being checked. The formats are
described in src/swarmlab/cluster/rootfs_manifest.py.

Writes rootfs-manifest-receipt.json and rootfs-manifest-receipt.md into the existing --out
directory and never replaces a file. No path component may be a symlink or "..".

The JSON is written last and completes the receipt. A receipt counts only if both files exist and
markdown_sha256 in the JSON is the SHA-256 of the Markdown. If an interrupted run left one file
alone, the next run exits 4. Delete that file, or use another --out directory, and run again.

Exit codes:
    0  SECURITY_ACCEPTED
    1  REFUSED: a digest, file or policy violation
    2  invalid arguments
    3  INCOMPLETE: a file, field or pin is missing, and nothing else is wrong
    4  the receipts could not be written, whatever the verdict was
    5  DEV_ONLY: no violation, but the jailer is off or the network is not isolated
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster.rootfs_manifest import IncompleteReceiptError, publish, verify

EXIT_CODES = {"SECURITY_ACCEPTED": 0, "REFUSED": 1, "INCOMPLETE": 3, "DEV_ONLY": 5}
EXIT_NOT_WRITTEN = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # The default message repeats arguments, which can hold paths.
        self.exit(2, "Invalid arguments: need --manifest, --pins, --artifacts and --out.\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--manifest", type=Path, required=True, help="manifest to check")
    parser.add_argument("--pins", type=Path, required=True, help="trusted pins file")
    parser.add_argument("--artifacts", type=Path, required=True, help="directory with the files")
    parser.add_argument("--out", type=Path, required=True, help="existing receipt directory")
    args = parser.parse_args(argv)
    report = verify(args.manifest, args.pins, args.artifacts)
    try:
        publish(report, args.out)
    except IncompleteReceiptError:
        print(
            "No receipt written: an earlier receipt here is incomplete and does not count. If no "
            "other check is running, delete its remaining file or use another --out directory, "
            "then run again.",
            file=sys.stderr,
        )
        return EXIT_NOT_WRITTEN
    except FileExistsError:
        print("No receipt written: one already exists.", file=sys.stderr)
        return EXIT_NOT_WRITTEN
    except (OSError, ValueError):
        print("No receipt written: output directory is not usable.", file=sys.stderr)
        return EXIT_NOT_WRITTEN
    failing = {check.id: check.status for check in report.failing}
    print(json.dumps({"failing": failing, "verdict": report.verdict}, sort_keys=True))
    return EXIT_CODES[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
