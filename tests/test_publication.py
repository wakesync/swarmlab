import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import Attempt, ProblemSpec, VerificationReceipt, ed25519
from swarmlab.contracts import publication as p
from witness_signing import WITNESS_KEY, sign_receipt

PUB = ed25519.keypair_from_seed(b"a" * 32)
D = "b" * 64
BASE = "a" * 40
NOW = "2026-12-25T00:00:00Z"


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def receipt() -> VerificationReceipt:
    problem = ProblemSpec.model_validate(
        dict(
            problem_id="task",
            title="Task",
            description="benchmark",
            repo_url="https://example.org",
            base_sha=BASE,
            verifier=dict(command=["test"], metric_key="score", direction="maximize"),
        )
    )
    attempt = Attempt.model_validate(
        dict(
            attempt_id=D,
            problem_id="task",
            base_sha=BASE,
            contributor_id="builder",
            model=dict(family="test", model_name="test"),
            hypothesis="faster",
            patch_diff="patch",
            created_at=NOW,
        )
    )
    r = VerificationReceipt.model_validate(
        dict(
            receipt_id=D,
            attempt_id=D,
            problem_id="task",
            verdict="pass",
            sandbox_kind="openswarm_firecracker",
            security_acceptance=True,
            stdout_sha256=D,
            stderr_sha256=D,
            duration_seconds=1,
            environment_digest=D,
            replayed_from_base_sha=BASE,
            verified_at=NOW,
            metric_value=1.0,
            evidence_level=3,
        )
    )
    return sign_receipt(r, problem, attempt)


def fixture(executable: bool = False) -> dict[str, Any]:
    obj: dict[str, Any] = dict(
        metadata=dict(
            schema="swarmlab-srps/v0.1",
            version=1,
            parent_publication_id=None,
            track_class="executable" if executable else "empirical",
            track_id="task",
            topic="topic",
            created_at=NOW,
            swarm=dict(
                code_commit=BASE,
                models=[dict(served_model="test", role="builder")],
                episodes=1,
                spend_usd="1.020",
                spend_basis="router_equivalent",
            ),
            heldout=dict(status="sealed", split_sha256=D, sealed_runs=1),
            limitations=["small sample"],
        ),
        report="Score increased [c]",
        graph=dict(
            conflicts="none",
            claims=dict(
                c=dict(
                    tier="human_effect",
                    status="supported",
                    evidence=[dict(source_id="s", quote="increased", offset=6)],
                )
            ),
        ),
        corpus=dict(
            sources=dict(
                s=dict(
                    title="Study",
                    study_id="one",
                    tier="human_effect",
                    text="Score increased",
                    sha256=digest("Score increased"),
                    licence="CC0",
                    fetch_receipt="fetch",
                    retracted=False,
                )
            ),
            registry=dict(s="Study"),
            search_strategy="all",
            search_date="2026-12-25",
            exclusion_rules="duplicates",
        ),
        ledger=dict(
            started=1,
            totals=dict(
                promoted=1,
                verified_not_promoted=0,
                screened_out=0,
                rejected=0,
                no_patch=0,
                infra_error=0,
            ),
            episodes=dict(
                e=dict(
                    outcome="promoted",
                    hypothesis="higher",
                    conditions="standard",
                    evidence="c",
                    retry="larger sample",
                )
            ),
            screened=["s"],
            included=["s"],
        ),
        audit=dict(
            sealed_ids=["hidden-42"],
            checks={
                name: dict(version="1", inputs=[D], result="pass")
                for name in (
                    "baseline",
                    "hostile_mutants",
                    "blind_grader_1",
                    "blind_grader_2",
                    "disagreements",
                    "citations",
                )
            },
        ),
    )
    if executable:
        r = receipt()
        obj["receipts"] = [r.model_dump(mode="json")]
        obj["graph"]["claims"]["c"].update(
            tier="executable", evidence=[dict(receipt_id=r.receipt_id)]
        )
        obj["harness"] = dict(
            repo_url="https://example.org",
            base_commit=BASE,
            problem_id="task",
            patch_sha256=digest("patch"),
            verifier_command=["test"],
            metric="score",
            direction="maximize",
            environment_digest=D,
            dataset_digests=[D],
            replicate_count=1,
            noise_floor=0,
            hostile_mutants=[digest("false")],
        )
    return obj


def build(path: Path, obj: dict[str, Any]) -> None:
    p.build_srps_bundle(p.Bundle.model_validate(obj), path, PUB.seed)


def verify(path: Path) -> p.Result:
    return p.verify_srps_bundle(
        path,
        trusted_publisher_keys=[PUB.public_key_hex],
        trusted_witness_keys=[WITNESS_KEY.public_key_hex],
    )


@pytest.mark.parametrize("executable", [True, False])
def test_round_trip(tmp_path: Path, executable: bool) -> None:
    path = tmp_path / "out"
    obj = fixture(executable)
    build(path, obj)
    assert verify(path).exit_code == 0, verify(path)
    with pytest.raises(FileExistsError):
        build(path, obj)
    assert list(tmp_path.iterdir()) == [path]
    for f in path.rglob("*"):
        if f.is_dir():
            continue
        raw = f.read_bytes()
        f.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        assert verify(path).exit_code == 1, f
        f.write_bytes(raw)


@pytest.mark.parametrize(
    "code",
    [
        "MANIFEST_SIGNATURE_INVALID",
        "UNTRUSTED_PUBLISHER",
        "FILE_SET_MISMATCH",
        "RECEIPT_UNSIGNED_OR_FORGED",
        "RECEIPT_BINDING_MISMATCH",
        "UNSUPPORTED_CLAIM",
        "TIER_OVERREACH",
        "PHANTOM_CITATION",
        "RETRACTED_SUPPORT",
        "HELDOUT_LEAK",
        "DEAD_ENDS_UNACCOUNTED",
        "SENSITIVE_CONTENT",
        "CITATION_LOOKUP_FAILED",
        "CHECK_NOT_RUN",
        "QUORUM_INCOMPLETE",
    ],
)
def test_codes(tmp_path: Path, code: str) -> None:
    path = tmp_path / "out"
    obj = fixture(code.startswith(("RECEIPT", "QUORUM")))
    claim = obj["graph"]["claims"]["c"]
    match code:
        case "RECEIPT_UNSIGNED_OR_FORGED":
            obj["receipts"][0]["signature_hex"] = "0" * 128
        case "RECEIPT_BINDING_MISMATCH":
            obj["harness"]["base_commit"] = "c" * 40
        case "UNSUPPORTED_CLAIM":
            claim["evidence"] = []
        case "TIER_OVERREACH":
            obj["corpus"]["sources"]["s"]["tier"] = "animal"
        case "PHANTOM_CITATION":
            obj["corpus"]["registry"]["s"] = "Other"
        case "RETRACTED_SUPPORT":
            obj["corpus"]["sources"]["s"]["retracted"] = True
        case "HELDOUT_LEAK":
            obj["audit"]["traces"] = ["hidden-42"]
        case "DEAD_ENDS_UNACCOUNTED":
            del obj["ledger"]["episodes"]["e"]["outcome"]
        case "SENSITIVE_CONTENT":
            obj["report"] = "heart rate 90 [c]"
        case "CITATION_LOOKUP_FAILED":
            obj["corpus"]["lookup_failed"] = ["s"]
        case "CHECK_NOT_RUN":
            del obj["audit"]["checks"]["citations"]["result"]
        case "QUORUM_INCOMPLETE":
            claim["status"] = "independently_replicated"
        case _:
            pass
    build(path, obj)
    if code == "MANIFEST_SIGNATURE_INVALID":
        f = path / p.MANIFEST
        f.write_bytes(f.read_bytes().replace(b"1.020", b"1.021"))
    if code == "FILE_SET_MISMATCH":
        (path / "report.md").unlink()
    result = (
        p.verify_srps_bundle(path, trusted_publisher_keys=[], trusted_witness_keys=[])
        if code == "UNTRUSTED_PUBLISHER"
        else verify(path)
    )
    assert code in result.codes, result
    assert result.exit_code == (
        2 if code in ("CHECK_NOT_RUN", "CITATION_LOOKUP_FAILED", "QUORUM_INCOMPLETE") else 1
    ), result


@pytest.mark.parametrize("raw", [b'{"x":1,"x":1}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e999}'])
def test_json(raw: bytes) -> None:
    with pytest.raises(ValueError):
        p.parse(raw)


@pytest.mark.parametrize("money", [1.2, "NaN", "-1", "Inf", "1e999"])
def test_money(money: object) -> None:
    obj = fixture()
    obj["metadata"]["swarm"]["spend_usd"] = money
    with pytest.raises(ValueError):
        p.Bundle.model_validate(obj)


def test_files_and_trust(tmp_path: Path) -> None:
    path = tmp_path / "bundle"
    build(path, fixture(True))
    assert (
        p.FORGED
        in p.verify_srps_bundle(
            path,
            trusted_publisher_keys=[PUB.public_key_hex],
            trusted_witness_keys=[PUB.public_key_hex, WITNESS_KEY.public_key_hex],
        ).codes
    )
    f = path / "report.md"
    original = f.rename(tmp_path / "original")
    f.symlink_to(original)
    assert p.MISMATCH in verify(path).codes
    f.unlink()
    os.mkfifo(f)
    assert p.MISMATCH in verify(path).codes


def test_disclosure_and_precedence(tmp_path: Path) -> None:
    obj = fixture()
    check = obj["audit"]["checks"]["grim"] = dict(version="1", inputs=[D], result="fail")
    build(tmp_path / "a", obj)
    assert verify(tmp_path / "a").exit_code == 0
    check["affected_claims"] = ["c"]
    obj["corpus"]["lookup_failed"] = ["s"]
    build(tmp_path / "b", obj)
    result = verify(tmp_path / "b")
    assert result.exit_code == 1 and result.codes == ["CITATION_LOOKUP_FAILED", "UNSUPPORTED_CLAIM"]


@pytest.mark.parametrize(
    "line,code",
    [
        ("Uncited result.", p.UNSUPPORTED),
        ("Higher. Better [c]", p.UNSUPPORTED),
        ("/" + "home/private/project [c]", "SENSITIVE_CONTENT"),
        ("password=example_private_value [c]", "SENSITIVE_CONTENT"),
    ],
)
def test_report(tmp_path: Path, line: str, code: str) -> None:
    obj = fixture()
    obj["report"] = line
    build(tmp_path / "out", obj)
    assert code in verify(tmp_path / "out").codes


def test_schema_and_key_separation(tmp_path: Path) -> None:
    obj = fixture(True)
    with pytest.raises(ValueError):
        p.build_srps_bundle(p.Bundle.model_validate(obj), tmp_path / "out", WITNESS_KEY.seed)
    obj["metadata"]["unknown"] = 1
    with pytest.raises(ValueError):
        build(tmp_path / "out", obj)
    assert not list(tmp_path.iterdir())


def test_cli(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/srps.py"

    def run(*args: str | Path) -> str:
        return subprocess.check_output([sys.executable, "-B", script, *args], cwd="/", text=True)

    assert "build" in run("--help")
    spec, key, out, report = [tmp_path / n for n in ("spec", "key", "out", "report")]
    key.write_text(PUB.seed.hex())
    key.chmod(0o600)
    spec.write_text(json.dumps(fixture(True)))
    run("build", spec, "--publisher-seed", key, "--output-dir", out)
    assert "VALID" in run(
        "verify",
        out,
        "--trusted-publisher-key",
        PUB.public_key_hex,
        "--trusted-witness-key",
        WITNESS_KEY.public_key_hex,
        "--output-dir",
        report,
    )
    assert (report / "verification.md").is_file() and (report / "verification.json").is_file()
