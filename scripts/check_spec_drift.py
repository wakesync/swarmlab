"""Strict digest-only subset of shadow-stack drift for CI."""

import hashlib
import re
from pathlib import Path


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
    required: dict[str, set[str]] = {
        "relay_lineage": {"src/swarmlab/core/relay.py", "tests/test_relay_itf.py"},
        "jobticket_lifecycle": {
            "src/swarmlab/cluster/redemption.py",
            "src/swarmlab/cluster/worker_ticket.py",
            "src/swarmlab/cluster/ticket_issuer.py",
            "src/swarmlab/core/jobticket.py",
            "tests/test_itf_jobticket.py",
        },
        "rlvr_session_lifecycle": {
            "src/swarmlab/core/rlvr_session.py",
            "src/swarmlab/rlvr/env_server.py",
        },
    }
    missing = required.get(spec.stem, set()) - covered
    if missing:
        raise ValueError(f"{spec}: missing drift inputs {sorted(missing)}")
    if (
        spec.name == "gateway_lease_lifecycle.qnt"
        and not {
            "src/swarmlab/core/gateway_lease.py",
            "src/swarmlab/cluster/gateway_lease.py",
        }
        <= covered
    ):
        raise ValueError(f"{spec}: missing gateway lease drift inputs")
    h = hashlib.sha256()
    for path in sorted(covered):
        h.update(path.encode() + b"\0" + (root / path).read_bytes() + b"\0")
    if h.hexdigest() != digest[1].lower():
        raise ValueError(f"{spec}: covered files changed, got {h.hexdigest()}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    specs = [p for p in (root / "specs").rglob("*") if p.suffix in {".qnt", ".dfy"}]
    if not specs:
        raise ValueError("missing formal specs")
    for spec in specs:
        verify(root, spec)
    print(f"PASS drift: {len(specs)} specs")
