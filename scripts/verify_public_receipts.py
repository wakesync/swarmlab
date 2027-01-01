#!/usr/bin/env python3
"""Check a signed V1 exhibit or historical receipt content.

v1 --root BUNDLE --manifest EXPECTATIONS --pins KEYRING
Supply both JSON files independently of BUNDLE. KEYRING is a public PinnedKeyring
with node_alias on every active key. EXPECTATIONS contains fact_id, base_sha,
verify_cmd_sha256, patch_sha256, attempt_public_id, dvr_manifest_sha256 (nullable),
min_distinct_signers and requests (an exact object mapping scheduled nonce to key_id).
Only sealed passes count. This does not authenticate performance metrics.

Example: uv run python scripts/verify_public_receipts.py v1 --root bundle --manifest policy.json --pins pins.json
Sample policy.json (replace example values with independently trusted expectations):
{
  "fact_id": "fact-01", "attempt_public_id": "60f7f2e0b526",
  "base_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "verify_cmd_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "patch_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
  "dvr_manifest_sha256": null, "min_distinct_signers": 1,
  "requests": {"rerun-01": "witness-01"}
}

Without --identity-file, legacy checks docs/receipts/2026-12-31 for privacy and verifies that
each redacted envelope agrees with itself, with its pinned patch and with the paired results. It
also recomputes the speedups that the FP2 report states, and checks its LIMITED evidence tier.

It does not check signatures then. The Witness signed the host name, worker instance and run
name, and the privacy scan refuses those, so the public copies lack them. The publisher can
pass them with --identity-file. That checks both Ed25519 signatures of every envelope against
the pinned keys, and that four kinds of altered copies are refused.

Exit codes: 0 all requested checks passed, 1 a check failed, 2 invalid CLI arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Final, NamedTuple, cast

from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.contracts.mission_control import scan_public_payload
from swarmlab.contracts.public_receipt import PinnedKeyring, PublicWitnessReceipt
from swarmlab.contracts.witness_output import observe_verifier_output
from swarmlab.dashboard.loss_curve import loads_strict
from swarmlab.dashboard.public_exhibit import (
    RECEIPT_DIR,
    WitnessEvidence,
    check_witness_evidence,
    load_public_exhibit,
)
from swarmlab.dashboard.static_export import StaticExportError
from swarmlab.harness._secret_guard import detect_credential
from swarmlab.telemetry import flusher

ROOT: Final = Path(__file__).resolve().parents[1]
RECEIPTS: Final = ROOT / "docs" / "receipts" / "2026-12-31"
SCHEMA: Final = "swarmlab.redacted-witness-envelope.v1"
MAX_FILES: Final = 64
MAX_ENTRIES: Final = 80
MAX_FILE_BYTES: Final = 512 * 1024
MAX_TOTAL_BYTES: Final = 4 * 1024 * 1024
REPORTS: Final = (
    "6node-360vm-scale.md",
    "README.md",
    "fp2-witness-6wave-climb.md",
    "gate1-vast-sm120.md",
    "t104-live-hibernation-density.md",
    "v1e06-live-gpu-lora-rlvr-pilot.md",
    "v1e06-loop2-rlvr.md",
    "v3e01-24t-v2-autonomous-fleet.md",
)
FP2_REPORT: Final = "fp2-witness-6wave-climb.md"
# No envelope has a signed hostile replay, so none can count above LIMITED.
EVIDENCE_TIER: Final = "LIMITED"
PAIRED_SPEEDUP: Final = "2.0168"
UNPAIRED_SPEEDUP: Final = "2.2375"
METRIC: Final = "verify_wall_s"
PROBLEM: Final = "fp2-verifier-indexer-cpu"
BASE_SHA: Final = "12e02cc2c09834385fe202cb0fd27a4ec8ac4adf"
MIRROR_TREE: Final = "5d716d7a59e76651cfa4c9307e8718ecfee34b7706e7948c3ffa89cdb8d274a4"
COMMAND: Final = (
    "python3 -B scripts/bench_fp2_verifier.py --profile verifier-indexer --reps 5 --warmup 1 --json"
)
# Each worker restart made a new key. Nobody pinned these keys before the runs.
WITNESS_KEYS: Final[Mapping[str, str]] = {
    "node-03-a": "56cce8d145758c7fe8b5f328333895ce8daa9debb06fd474b932d661b9cb5614",
    "node-03-b": "a0dad4269821938a02c6d3b37a72648d051b7abd598899f7600106e4e0b2dbfb",
    "node-03-c": "6e3b2c7e30d055453994f5aa1218388e6b33e145e0c18aff29b9237882a7fb34",
}
PATCHES: Final[Mapping[str, str]] = {
    "baseline": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "60f7f2e0": "9a5cccc632d1480d9d6457c2ed758cf1a34b99bc0767b303f7265364233c9806",
    "daefee3c": "aaabc15c0bb9fafb63474a0c7d035c071aaf2acf855646918c714e2e2c3933e1",
    "09fb09f6": "223a5899766a0ea775d3c47917afb5c26226ba488a04b31232c51be953c5c3d6",
    "b255c293": "c9820b2af8661ba3fe33f868cfb4b7fae140911acefb6163fcaa8e9187870f8b",
    "2b6e55cd": "db6cc2558a5f80812564a0e584af1a1c40f766e96ee29b5ba3b66b2396bbec99",
    "4af26721": "10580125e3ef4e6ac4885c7070a75ba5640e529b1d9e0b5a67050e820f8af3ae",
    "39026cea": "46423573f623f37565167c0c74d2baad3742badd992061bec7ed1371226afa78",
    "3b99d116": "18b1ccd5b4811a7083c103879580157779f4e5ca526760c3446bed8c88032b21",
    "a9740a9c": "80c1502e89b3a3932b2ef66731d39f389913c55ec8b41f991f9b8752be8cd2ec",
}


class Pair(NamedTuple):
    wave: str
    control: str
    candidate: str
    confirmed: bool
    key_id: str


PAIRS: Final = (
    Pair("01", "60f7f2e0", "daefee3c", True, "node-03-b"),
    Pair("02", "daefee3c", "09fb09f6", True, "node-03-b"),
    Pair("03", "09fb09f6", "b255c293", True, "node-03-b"),
    Pair("03b", "b255c293", "2b6e55cd", True, "node-03-b"),
    Pair("04", "2b6e55cd", "4af26721", True, "node-03-b"),
    Pair("05", "4af26721", "39026cea", True, "node-03-c"),
    Pair("06", "39026cea", "3b99d116", True, "node-03-c"),
    Pair("06b", "3b99d116", "a9740a9c", False, "node-03-c"),
)


class ReceiptError(ValueError):
    """A receipt check failed."""


class Report(NamedTuple):
    files_scanned: int
    envelopes: int
    signatures: int
    tampers_refused: int


Json = dict[str, Any]


def expected_envelopes() -> dict[str, tuple[str, str]]:
    """Map every envelope file to its candidate and key ID."""
    expected = {"00-baseline.json": ("baseline", "node-03-a")}
    for pair in PAIRS:
        expected[f"{pair.wave}-control-{pair.control}.json"] = (pair.control, pair.key_id)
        expected[f"{pair.wave}-candidate-{pair.candidate}.json"] = (pair.candidate, pair.key_id)
    return expected


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ReceiptError(message)


def _read_regular_text(path: Path, label: str, *, max_bytes: int) -> tuple[str, int]:
    """Read a regular non-symlink file up to ``max_bytes`` without blocking on special files."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        lstat = path.lstat()
    except OSError as exc:
        raise ReceiptError(f"{label}: unreadable ({type(exc).__name__})") from None
    _need(not stat.S_ISLNK(lstat.st_mode), f"{label}: symlinks are not allowed")
    _need(stat.S_ISREG(lstat.st_mode), f"{label}: expected a regular file")
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ReceiptError(f"{label}: unreadable ({type(exc).__name__})") from None
    try:
        st = os.fstat(fd)
        _need(stat.S_ISREG(st.st_mode), f"{label}: expected a regular file")
        _need(st.st_size <= max_bytes, f"{label}: file exceeds {max_bytes} byte limit")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            _need(total <= max_bytes, f"{label}: file exceeds {max_bytes} byte limit")
            chunks.append(chunk)
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    try:
        return raw.decode("utf-8"), len(raw)
    except UnicodeDecodeError:
        raise ReceiptError(f"{label}: invalid UTF-8") from None


def _load(path: Path) -> Json:
    text, _ = _read_regular_text(path, path.name, max_bytes=MAX_FILE_BYTES)
    value: object = json.loads(text)
    _need(isinstance(value, dict), f"{path.name}: expected a JSON object")
    return cast(Json, value)


def scan_tree(root: Path) -> int:
    """Scan every file name and content for private data under strict I/O caps."""
    try:
        root_stat = root.lstat()
    except OSError as exc:
        raise ReceiptError(f"receipts root unreadable ({type(exc).__name__})") from None
    _need(not stat.S_ISLNK(root_stat.st_mode), "receipts root cannot be a symlink")
    _need(stat.S_ISDIR(root_stat.st_mode), "receipts root must be a directory")

    entries_seen = 0
    files_scanned = 0
    total_bytes = 0
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        children: list[tuple[str, Path, bool]] = []
        with os.scandir(current) as it:
            for entry in it:
                entries_seen += 1
                _need(entries_seen <= MAX_ENTRIES, f"receipts tree exceeds {MAX_ENTRIES} entries")
                child = Path(entry.path)
                name = child.relative_to(root).as_posix()
                st = entry.stat(follow_symlinks=False)
                _need(not stat.S_ISLNK(st.st_mode), f"{name}: symlinks are not allowed")
                is_dir = stat.S_ISDIR(st.st_mode)
                _need(is_dir or stat.S_ISREG(st.st_mode), f"{name}: non-regular file not allowed")
                children.append((name, child, is_dir))
        children.sort(key=lambda item: item[0])
        dirs: list[Path] = []
        for name, child, is_dir in children:
            if is_dir:
                findings = scan_public_payload(name)
                rules = sorted({finding.rule for finding in findings})
                _need(not rules, f"{name}: privacy scan found {', '.join(rules)}")
                dirs.append(child)
                continue
            files_scanned += 1
            _need(files_scanned <= MAX_FILES, f"receipts tree exceeds {MAX_FILES} files")
            text, size = _read_regular_text(child, name, max_bytes=MAX_FILE_BYTES)
            total_bytes += size
            _need(total_bytes <= MAX_TOTAL_BYTES, f"receipts tree exceeds {MAX_TOTAL_BYTES} bytes")
            findings = [*scan_public_payload(name), *scan_public_payload(text)]
            if child.suffix == ".json":
                findings.extend(scan_public_payload(json.loads(text)))
            rules = sorted({finding.rule for finding in findings})
            _need(not rules, f"{name}: privacy scan found {', '.join(rules)}")
            _need(detect_credential(text) is None, f"{name}: possible credential")
        stack.extend(reversed(dirs))
    _need(files_scanned > 0, "no receipts found")
    return files_scanned


def check_content(name: str, document: Json, candidate: str, key_id: str) -> Json:
    """Check one redacted envelope without its signatures. Return its benchmark output."""
    envelope = cast(Json, document["envelope"])
    run = cast(Json, envelope["runner"])
    _need(document["schema"] == SCHEMA, f"{name}: unknown schema")
    _need(
        (document["candidate"], document["key_id"], document["node_alias"])
        == (candidate, key_id, "node-03"),
        f"{name}: wrong candidate, key or node",
    )
    _need(envelope["patch_sha256"] == PATCHES[candidate], f"{name}: wrong patch")
    _need(
        document["command"] == COMMAND
        and envelope["verify_cmd_sha256"] == hashlib.sha256(COMMAND.encode()).hexdigest(),
        f"{name}: wrong command",
    )
    _need(
        (envelope["base_sha"], envelope["mirror_tree_sha256"], envelope["problem_id"])
        == (BASE_SHA, MIRROR_TREE, PROBLEM),
        f"{name}: wrong source or problem",
    )
    _need(
        envelope["security_acceptance"] is True
        and run["network_mode"] == "none"
        and run["network_interfaces"] == 0
        and run["rootfs_read_only"] is True
        and run["guest_uid"] > 0
        and run["firecracker_rc"] == 0,
        f"{name}: not a sealed run",
    )
    _need(
        not any("hostile" in key.lower() for key in (*document, *envelope, *run)),
        f"{name}: hostile replay fields do not fit the {EVIDENCE_TIER} tier",
    )
    observed = observe_verifier_output(
        run["stdout"],
        exit_code=run["exit_code"],
        timed_out=run["timed_out"],
        command=COMMAND,
        problem_id=PROBLEM,
        metric_key=METRIC,
        parse_mode="json_stdout",
        stderr=run["stderr"],
        firecracker_rc=run["firecracker_rc"],
    )
    _need(observed.outcome == "pass", f"{name}: the run did not pass")
    bench = cast(Json, json.loads(run["stdout"]))
    _need(
        envelope["signed_metric_value"] == observed.metric_value == bench[METRIC],
        f"{name}: the score does not match the output",
    )
    _need(
        bench["honest_verified"] == 3
        and bench["differential_identical"] == 3
        and bench["altered_rejected"] >= 300,
        f"{name}: benchmark checks are incomplete",
    )
    return bench


def check_pairs(benches: Mapping[str, Json]) -> None:
    """A win needs its slowest rep to beat the fastest rep of its control."""
    for pair in PAIRS:
        control = benches[f"{pair.wave}-control-{pair.control}.json"]
        candidate = benches[f"{pair.wave}-candidate-{pair.candidate}.json"]
        separated = candidate["verify_wall_max_s"] < control["verify_wall_min_s"]
        _need(separated is pair.confirmed, f"wave {pair.wave}: the stated verdict is wrong")


def check_speedups(benches: Mapping[str, Json]) -> None:
    """Recompute the product of the confirmed pairs and the unpaired total."""
    paired = math.prod(
        benches[f"{pair.wave}-control-{pair.control}.json"][METRIC]
        / benches[f"{pair.wave}-candidate-{pair.candidate}.json"][METRIC]
        for pair in PAIRS
        if pair.confirmed
    )
    record = [pair for pair in PAIRS if pair.confirmed][-1]
    last = benches[f"{record.wave}-candidate-{record.candidate}.json"]
    unpaired = benches["00-baseline.json"][METRIC] / last[METRIC]
    _need(f"{paired:.4f}" == PAIRED_SPEEDUP, "the paired speedup is wrong")
    _need(f"{unpaired:.4f}" == UNPAIRED_SPEEDUP, "the unpaired speedup is wrong")


# The signed host, worker and run names are withheld, so the report must say what that costs.
WITHHELD_SIGNATURE_CAVEATS = (
    "**No signature that a reader can check.** The envelopes are signed, "
    "but these copies lack names that the signatures cover.",
    "The host name, worker instance and run name were removed. "
    "Those names are part of the signed bytes, "
    "so **a reader cannot verify the signatures from these copies**.",
)


def check_fp2_report(text: str) -> None:
    """The report must state the speedups, the evidence tier and the signature limits."""
    for phrase in (
        f"multiply to {PAIRED_SPEEDUP}x",
        f"a factor of {UNPAIRED_SPEEDUP}",
        f"**Evidence tier: `{EVIDENCE_TIER}`.**",
        *WITHHELD_SIGNATURE_CAVEATS,
    ):
        _need(phrase in text, f"{FP2_REPORT}: missing statement: {phrase}")


def _flip(signature: str) -> str:
    return ("0" if signature[0] != "0" else "1") + signature[1:]


def altered_copies(envelope: Json) -> dict[str, Json]:
    """Return four copies that no valid signature may cover."""
    copies = {
        name: deepcopy(envelope)
        for name in ("receipt signature", "envelope signature", "metric", "output byte")
    }
    copies["receipt signature"]["signature_hex"] = _flip(envelope["signature_hex"])
    copies["envelope signature"]["envelope_signature_hex"] = _flip(
        envelope["envelope_signature_hex"]
    )
    copies["metric"]["signed_metric_value"] = envelope["signed_metric_value"] / 2
    # The trailing newline is the only byte that can change without changing the parsed output.
    stdout = envelope["runner"]["stdout"]
    copies["output byte"]["runner"]["stdout"] = stdout[:-1] + " "
    return copies


def check_signatures(name: str, envelope: Json, public_key_hex: str) -> tuple[int, int]:
    """Check both signatures of a complete envelope, then that altered copies are refused."""

    def check(candidate: Json) -> str:
        evidence = WitnessEvidence(
            envelope=candidate,
            public_key_hex=public_key_hex,
            command=COMMAND,
            metric_key=METRIC,
            parse_mode="json_stdout",
        )
        return check_witness_evidence(evidence, envelope["patch_sha256"])

    _need(envelope["runner"]["stdout"].endswith("\n"), f"{name}: unexpected output ending")
    try:
        outcome = check(envelope)
    except StaticExportError as exc:
        raise ReceiptError(f"{name}: {exc}") from None
    _need(outcome == "pass", f"{name}: the signed run did not pass")
    copies = altered_copies(envelope)
    for kind, copy in copies.items():
        try:
            check(copy)
        except StaticExportError as exc:
            # Any other refusal would not show that the signature covers this field.
            _need("no valid signature" in str(exc), f"{name}: {kind}: refused for another reason")
        else:
            raise ReceiptError(f"{name}: an altered {kind} was accepted")
    return 2, len(copies)


def complete(document: Json, identity: Json, public_key_hex: str) -> Json:
    """Put the withheld names back. They may not replace a published value."""
    public = cast(Json, document["envelope"])
    extra = cast(Json, identity["envelope"])
    extra_run = cast(Json, identity["runner"])
    _need(
        not (extra.keys() & public.keys() or extra_run.keys() & public["runner"].keys()),
        "the identity file replaces a published value",
    )
    signer = {"signer_pubkey_hex": public_key_hex}
    return {**public, **extra, **signer, "runner": {**public["runner"], **extra_run}}


def verify(root: Path, identity_file: Path | None = None) -> Report:
    """Run every check on the receipts under ``root``."""
    files = scan_tree(root)
    top_entries = {path.name: path for path in root.iterdir()}
    expected_top = set(REPORTS) | {"fp2-envelopes"}
    _need(top_entries.keys() == expected_top, "unexpected report files")
    for name in REPORTS:
        _need(stat.S_ISREG(top_entries[name].lstat().st_mode), f"{name}: expected a regular file")
    expected = expected_envelopes()
    folder = top_entries["fp2-envelopes"]
    _need(stat.S_ISDIR(folder.lstat().st_mode), "fp2-envelopes: expected a directory")
    env_entries = {path.name: path for path in folder.iterdir()}
    _need(env_entries.keys() == expected.keys(), "unexpected envelope files")
    for name, path in env_entries.items():
        _need(stat.S_ISREG(path.lstat().st_mode), f"fp2-envelopes/{name}: expected a regular file")
    documents = {name: _load(folder / name) for name in expected}
    benches = {name: check_content(name, documents[name], *expected[name]) for name in expected}
    nonces = {document["envelope"]["request_nonce"] for document in documents.values()}
    _need(len(nonces) == len(documents), "two envelopes share one request nonce")
    check_pairs(benches)
    check_speedups(benches)
    report, _ = _read_regular_text(root / FP2_REPORT, FP2_REPORT, max_bytes=MAX_FILE_BYTES)
    check_fp2_report(report)
    signatures = refused = 0
    if identity_file is not None:
        identities = _load(identity_file)
        _need(identities.keys() == expected.keys(), "the identity file does not match")
        for name, (_, key_id) in expected.items():
            key = WITNESS_KEYS[key_id]
            counts = check_signatures(name, complete(documents[name], identities[name], key), key)
            signatures += counts[0]
            refused += counts[1]
    return Report(files, len(documents), signatures, refused)


class Expectations(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    fact_id: str
    base_sha: str
    verify_cmd_sha256: str
    patch_sha256: str
    attempt_public_id: str
    dvr_manifest_sha256: str | None
    min_distinct_signers: int = Field(ge=1)
    requests: dict[str, str] = Field(min_length=1)


def _policy_file(path: Path, root: Path) -> bytes:
    _need(not path.resolve().is_relative_to(root.resolve()), "policy inside exhibit")
    text, _ = _read_regular_text(path, "policy", max_bytes=MAX_FILE_BYTES)
    return text.encode("utf-8")


def verify_v1(root: Path, manifest: Path, pins: Path) -> int:
    policy = Expectations.model_validate(loads_strict(_policy_file(manifest, root)))
    wire = _policy_file(pins, root)
    data = loads_strict(wire)
    if not isinstance(data, dict):
        raise ReceiptError("invalid public pins")
    pins_data = cast(Json, data)
    raw_keys: object = pins_data.get("keys")
    if not isinstance(raw_keys, list):
        raise ReceiptError("invalid public pins")
    ring = PinnedKeyring.model_validate({**pins_data, "keys": tuple(cast(list[object], raw_keys))})
    _need(all(k.node_alias for k in ring.keys if k.status == "active"), "missing alias")
    bundle = load_public_exhibit(
        root,
        flusher,
        keyring=ring,
        require_signed=True,
        expected_fact_id=policy.fact_id,
        expected_base_sha=policy.base_sha,
        expected_verify_cmd_sha256=policy.verify_cmd_sha256,
        expected_request_nonces=tuple(policy.requests),
        min_distinct_signers=policy.min_distinct_signers,
    )
    exhibit = bundle.exhibit
    _need(
        (exhibit.patch_sha256, exhibit.attempt_public_id, exhibit.dvr_manifest_sha256)
        == (policy.patch_sha256, policy.attempt_public_id, policy.dvr_manifest_sha256),
        "unexpected exhibit",
    )
    # Use only the canonical, signature-checked snapshot, never reopen downloaded files.
    scheduled = dict(policy.requests)
    for name, raw in bundle.files.items():
        if name.startswith(f"{RECEIPT_DIR}/"):
            receipt = PublicWitnessReceipt.model_validate_json(raw)
            _need(scheduled.pop(receipt.request_nonce, None) == receipt.key_id, "wrong signer")
    _need(
        not scheduled and sum(s.kind == "rerun" for s in exhibit.stages) == len(policy.requests),
        "rerun count mismatch",
    )
    return len(policy.requests)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    public = modes.add_parser("v1")
    for flag in ("--root", "--manifest", "--pins"):
        public.add_argument(flag, type=Path, required=True)
    legacy = modes.add_parser("legacy")
    legacy.add_argument("--root", type=Path, default=RECEIPTS)
    legacy.add_argument(
        "--identity-file", type=Path, help="Publisher only: the withheld names, for signatures"
    )
    args = parser.parse_args(argv)
    if args.mode == "v1":
        try:
            count = verify_v1(args.root, args.manifest, args.pins)
        except (ReceiptError, StaticExportError, OSError, ValueError, TypeError, RecursionError):
            print("FAILED: V1 receipt or policy rejected", file=sys.stderr)
            return 1
        print(f"Verified {count} sealed V1 pass receipts against supplied policy")
        return 0
    try:
        report = verify(args.root, args.identity_file)
    except ReceiptError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAILED: unreadable receipts ({type(exc).__name__})", file=sys.stderr)
        return 1
    print(f"Privacy scan: {report.files_scanned} files, 0 findings")
    print(f"Envelope content: {report.envelopes} consistent, {len(PAIRS)} paired verdicts match")
    print(f"FP2 speedup: {PAIRED_SPEEDUP}x paired, {UNPAIRED_SPEEDUP}x unpaired")
    print(f"FP2 evidence tier: {EVIDENCE_TIER}, no Surface C hostile replay attestations")
    if args.identity_file is None:
        print("Signatures: NOT CHECKED. The public copies lack names that the Witness signed.")
    else:
        print(f"Signatures: {report.signatures} valid, {report.tampers_refused} altered refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
