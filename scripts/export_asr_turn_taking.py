"""Export a fresh standalone ASR git repository or verify an existing pin."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.adapters.asr_standalone import export, verify_standalone


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--verify", metavar="SHA")
    args = parser.parse_args()
    try:
        sha = export(args.repo) if args.verify is None else args.verify
        verify_standalone(args.repo, sha)
        print(sha)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
