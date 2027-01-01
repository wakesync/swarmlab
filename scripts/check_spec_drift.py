"""Strict digest-only subset of shadow-stack drift for CI."""

import hashlib
import json
import re
from pathlib import Path


def coverage(directory: Path) -> dict[str, list[str]]:
    manifest: dict[str, list[str]] = json.loads((directory / "coverage.json").read_text())
    specs = {path.stem for path in directory.glob("*.qnt")}
    if not specs or specs != manifest.keys():
        raise ValueError(f"Quint coverage mismatch: {sorted(specs ^ manifest.keys())}")
    return manifest


def verify(root: Path, spec: Path) -> None:
    header = "\n".join(spec.read_text().splitlines()[:40])
    files = re.search(r"(?m)^// covered_files: (.+)$", header)
    digest = re.search(r"(?m)^// last_checked_digest: ([a-fA-F0-9]{64})$", header)
    if not files or not digest:
        raise ValueError(f"{spec}: missing digest header")
    covered: set[str] = set()
    for pattern in files[1].strip("[]").split(","):
        pattern = pattern.strip().strip("'\"")
        matches = {p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file()}
        if not matches:
            raise ValueError(f"{spec}: unmatched {pattern}")
        covered.update(matches)
    if spec.suffix == ".qnt":
        required = coverage(spec.parent).get(spec.stem)
        if not required or covered != set(required):
            raise ValueError(f"{spec}: drift inputs differ from coverage.json")
    h = hashlib.sha256()
    for path in sorted(covered):
        h.update(path.encode() + b"\0" + (root / path).read_bytes() + b"\0")
    if h.hexdigest() != digest[1].lower():
        raise ValueError(f"{spec}: covered files changed, got {h.hexdigest()}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    coverage(root / "specs/quint")
    specs = [p for p in (root / "specs").rglob("*") if p.suffix in {".qnt", ".dfy"}]
    if not specs:
        raise ValueError("missing formal specs")
    for spec in specs:
        verify(root, spec)
    print(f"PASS drift: {len(specs)} specs")
