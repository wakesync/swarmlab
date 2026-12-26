import json
import os
import runpy
import subprocess
import sys
import time
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import witness_quorum_audit as wq
from swarmlab.contracts import Attempt, ProblemSpec, VerificationReceipt, ed25519
from swarmlab.contracts import publication as p
from witness_signing import WITNESS_KEY, seal, sign_receipt

PUB = ed25519.keypair_from_seed(b"a" * 32)
D = "b" * 64
BASE = "a" * 40
NOW = "2026-12-25T00:00:00Z"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/srps.py"
quorum_verdicts = runpy.run_path(str(SCRIPT))["quorum_verdicts"]
OTHER = ed25519.keypair_from_seed(b"z" * 32)
THIRD = ed25519.keypair_from_seed(b"y" * 32)
DAEMONS = {"d" * 32: WITNESS_KEY, "e" * 32: OTHER, "f" * 32: THIRD}


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def receipt(
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    run_id: str | None = None,
    nonce: str | None = None,
    patch: str = "patch",
    **changes: Any,
) -> VerificationReceipt:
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
            patch_diff=patch,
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
    return sign_receipt(
        VerificationReceipt.model_validate(r.model_dump() | changes),
        problem,
        attempt,
        key=key,
        run_id=run_id,
        nonce=nonce,
    )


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
            prompts=["public"],
            traces=["ran the verifier"],
            dev_data=["dev row"],
            sealed_ids=["hidden-42"],
            checks={
                name: dict(version="1", inputs=[D], result="pass")
                for name in (
                    ("baseline", "hostile_mutants")
                    if executable
                    else ("blind_grader_1", "blind_grader_2", "disagreements", "citations")
                )
            },
        ),
    )
    if executable:
        r = receipt()
        base = receipt(patch="", attempt_id="c" * 64, metric_value=0.5)
        obj["receipts"] = [x.model_dump(mode="json") for x in (r, base)]
        obj["audit"]["baseline_receipt_id"] = base.receipt_id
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
            baseline_metric=0.5,
            hostile_mutants=[digest("false")],
        )
    return obj


def finish(obj: dict[str, Any]) -> p.Bundle:
    """Fill in graders and check inputs that a test did not set itself."""
    claims = obj["graph"]["claims"]
    if obj["metadata"]["track_class"] == "executable":
        world = {
            k: v for k, v in claims.items() if v["tier"] not in ("executable", "computational")
        }
    else:
        world = claims
    for claim in world.values():
        claim.setdefault("certainty", "moderate")
    if world and "graders" not in obj["audit"]:
        judgements = {
            k: dict(tier=v["tier"], certainty=v["certainty"], reason="design")
            for k, v in world.items()
        }
        obj["audit"]["graders"] = [
            dict(grader_id=f"grader-{x}", family=f"family-{x}", judgements=judgements) for x in "ab"
        ]
    obj = deepcopy(obj)
    digests = sorted(p.component_digests(p.Bundle.model_validate(obj)).values())
    for check in obj["audit"]["checks"].values():
        if check["inputs"] == [D]:
            check["inputs"] = digests
    return p.Bundle.model_validate(obj)


def build(path: Path, obj: dict[str, Any]) -> None:
    p.build_srps_bundle(finish(obj), path, PUB.seed)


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
    result = verify(path)
    if executable:
        assert result == p.Result(verdict="VALID", codes=[])
    else:
        assert result == p.Result(
            verdict="INCOMPLETE", codes=["CHECK_NOT_RUN"], gaps=[p.PRIVACY_GAP]
        )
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
    obj = fixture(True)
    check = obj["audit"]["checks"]["grim"] = dict(version="1", inputs=[D], result="fail")
    check["unaffected_reason"] = "unrelated sample"
    build(tmp_path / "a", obj)
    assert verify(tmp_path / "a").exit_code == 0
    check["affected_claims"] = ["c"]
    obj["corpus"]["lookup_failed"] = ["s"]
    build(tmp_path / "b", obj)
    result = verify(tmp_path / "b")
    assert result.exit_code == 1 and result.codes == ["CITATION_LOOKUP_FAILED", "UNSUPPORTED_CLAIM"]
    del obj["corpus"]["lookup_failed"]
    obj["graph"]["claims"]["c"]["disclosures"] = ["GRIM"]
    assert checked(tmp_path, obj).verdict == "VALID"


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
    def run(*args: str | Path) -> str:
        return subprocess.check_output([sys.executable, "-B", SCRIPT, *args], cwd="/", text=True)

    assert "build" in run("--help")
    spec, key, out, report = [tmp_path / n for n in ("spec", "key", "out", "report")]
    key.write_text(PUB.seed.hex())
    key.chmod(0o600)
    obj = independent(receipt(evidence_level=4), second())
    spec.write_text(finish(obj).model_dump_json(by_alias=True))
    run("build", spec, "--publisher-seed", key, "--output-dir", out)
    for name, value in json.loads(run("digests", spec)).items():
        assert value == sha256((out / name).read_bytes()).hexdigest()
    registry = tmp_path / "hosts"
    fleet = {k: v.model_dump() for k, v in witnesses().witnesses.items()}
    registry.write_text(json.dumps(fleet))
    registry.chmod(0o600)
    assert '"VALID"' in run(
        "verify",
        out,
        "--trusted-publisher-key",
        PUB.public_key_hex,
        "--witness-registry",
        registry,
        "--trusted-witness-key",
        WITNESS_KEY.public_key_hex,
        "--trusted-witness-key",
        OTHER.public_key_hex,
        "--output-dir",
        report,
    )
    assert (report / "verification.md").is_file() and (report / "verification.json").is_file()


def checked(tmp_path: Path, obj: dict[str, Any]) -> p.Result:
    build(tmp_path / "out", obj)
    return verify(tmp_path / "out")


@pytest.mark.parametrize(
    "tier",
    [
        "animal",
        "mechanistic",
        "human_effect",
        "rct",
        "meta_analysis",
        "observational",
        "empirical",
    ],
)
@pytest.mark.parametrize("recompute", [True, False])
def test_world_boundary(tmp_path: Path, tier: str, recompute: bool) -> None:
    obj = fixture(True)
    claim = obj["graph"]["claims"]["c"]
    claim["tier"] = tier
    if recompute:
        obj["harness"]["recomputations"] = {"x": D}
        claim["evidence"] = [dict(recomputation_id="x")]
    assert "TIER_OVERREACH" in checked(tmp_path, obj).codes


@pytest.mark.parametrize("tier", ["human_effect", "observational", "rct", "meta_analysis"])
@pytest.mark.parametrize("source", ["animal", "mechanistic", "executable"])
def test_citation_boundary(tmp_path: Path, tier: str, source: str) -> None:
    obj = fixture()
    obj["graph"]["claims"]["c"]["tier"] = tier
    obj["corpus"]["sources"]["s"]["tier"] = source
    assert "TIER_OVERREACH" in checked(tmp_path, obj).codes


def witnesses(**second_entry: Any) -> wq.Registry:
    entries = {
        daemon: dict(
            pubkey_hex=key.public_key_hex, host_id=f"host-{n}", rootfs_sha256=D, active=True
        )
        for n, (daemon, key) in enumerate(DAEMONS.items())
    }
    entries["e" * 32] |= second_entry
    return wq.Registry({k: wq.Witness.model_validate(v) for k, v in entries.items()}, D)


def second(**changes: Any) -> VerificationReceipt:
    fields: dict[str, Any] = dict(evidence_level=4, daemon_id="e" * 32)
    return receipt(OTHER, **(fields | changes))


def dissent(verdict: str) -> VerificationReceipt:
    return receipt(THIRD, verdict=verdict, metric_value=None, evidence_level=0, daemon_id="f" * 32)


def account(obj: dict[str, Any], r: VerificationReceipt, outcome: str) -> None:
    """Add an episode that names ``r``."""
    ledger = obj["ledger"]
    ledger["episodes"]["extra"] = dict(
        ledger["episodes"]["e"], outcome=outcome, receipts=[r.receipt_id]
    )
    ledger["totals"][outcome] += 1
    ledger["started"] += 1
    obj["metadata"]["swarm"]["episodes"] += 1


def independent(*cited: VerificationReceipt) -> dict[str, Any]:
    obj = fixture(True)
    obj["receipts"] = [r.model_dump(mode="json") for r in cited] + obj["receipts"][1:]
    obj["graph"]["claims"]["c"].update(
        status="independently_replicated", evidence=[dict(receipt_id=r.receipt_id) for r in cited]
    )
    return obj


def verify_quorum(path: Path, registry: wq.Registry | None) -> p.Result:
    return p.verify_srps_bundle(
        path,
        trusted_publisher_keys=PUB.public_key_hex,
        trusted_witness_keys=[key.public_key_hex for key in DAEMONS.values()],
        quorum_audit=(lambda rows: quorum_verdicts(rows, registry)) if registry else None,
    )


@pytest.mark.parametrize(
    "mode,codes",
    [
        ("ok", []),
        ("no_registry", ["QUORUM_INCOMPLETE"]),
        ("same_host", ["QUORUM_INCOMPLETE"]),
        ("inactive", ["QUORUM_INCOMPLETE"]),
        ("unlisted", ["QUORUM_INCOMPLETE"]),
        ("run_id", [p.UNSUPPORTED]),
        ("nonce", [p.UNSUPPORTED]),
        ("limited", [p.UNSUPPORTED]),
        ("attempt", [p.UNSUPPORTED]),
        ("key", [p.UNSUPPORTED]),
        ("rootfs", [p.UNSUPPORTED]),
    ],
)
def test_quorum_parity(tmp_path: Path, mode: str, codes: list[str]) -> None:
    a = receipt(evidence_level=4)
    changes: dict[str, dict[str, Any]] = {
        "run_id": dict(run_id=a.run_id),
        "nonce": dict(nonce=a.request_nonce),
        "limited": dict(evidence_level=3),
        "attempt": dict(attempt_id="9" * 64),
        "unlisted": dict(daemon_id="8" * 32),
    }
    entry: dict[str, dict[str, Any]] = {
        "same_host": dict(host_id="host-0"),
        "inactive": dict(active=False),
        "key": dict(pubkey_hex="7" * 64),
        "rootfs": dict(rootfs_sha256="6" * 64),
    }
    b = second(**changes.get(mode, {}))
    registry = witnesses(**entry.get(mode, {}))
    build(tmp_path / "out", independent(a, b))
    result = verify_quorum(tmp_path / "out", None if mode == "no_registry" else registry)
    assert result.codes == codes
    if mode != "no_registry":
        expected = {"QUORUM_INCOMPLETE": "QUORUM_INCOMPLETE", p.UNSUPPORTED: "QUORUM_REFUSED"}
        verdict = expected[codes[0]] if codes else "QUORUM_VERIFIED"
        assert wq.audit([a, b], registry).verdict == verdict


@pytest.mark.parametrize("verdict", ["fail", "timeout", "rejected_vacuous"])
@pytest.mark.parametrize("outcome", [None, "promoted", "screened_out", "rejected"])
def test_dissent(tmp_path: Path, verdict: str, outcome: str | None) -> None:
    """Uncited dissent refuses the quorum even when the ledger accounts for it."""
    a, b, no = receipt(evidence_level=4), second(), dissent(verdict)
    obj = independent(a, b)
    obj["receipts"].append(no.model_dump(mode="json"))
    if outcome:
        account(obj, no, outcome)
    build(tmp_path / "out", obj)
    unaccounted = [] if outcome == "rejected" else [p.UNACCOUNTED]
    assert verify_quorum(tmp_path / "out", witnesses()).codes == [*unaccounted, p.UNSUPPORTED]
    assert wq.audit([a, b, no], witnesses()).verdict == "QUORUM_REFUSED"


def test_relabelled_dissent(tmp_path: Path) -> None:
    """``fail`` and ``rejected_vacuous`` share one signed outcome, so a relabel changes nothing."""
    old = dissent("fail")
    new = seal(
        VerificationReceipt.model_validate(old.model_dump() | dict(verdict="rejected_vacuous"))
    )
    assert new.signature_hex == old.signature_hex
    obj = independent(receipt(evidence_level=4), second())
    obj["receipts"].append(new.model_dump(mode="json"))
    build(tmp_path / "out", obj)
    assert verify_quorum(tmp_path / "out", witnesses()).codes == [p.UNACCOUNTED, p.UNSUPPORTED]


def test_security(tmp_path: Path) -> None:
    obj = fixture(True)
    r = receipt(
        security_acceptance=False,
        sandbox_kind="local_process",
        allow_unsandboxed_reason="test",
        evidence_level=2,
    )
    obj["receipts"] = [r.model_dump(mode="json")]
    obj["graph"]["claims"]["c"]["evidence"] = [dict(receipt_id=r.receipt_id)]
    assert p.FORGED in checked(tmp_path, obj).codes


@pytest.mark.parametrize(
    "change",
    [
        dict(prompts=[]),
        dict(traces=[]),
        dict(dev_data=[" \u200b"]),
        dict(sealed_ids=[]),
        dict(sealed_ids=[], sealed_digests=[digest("hidden-42")]),
        dict(sealed_digests=[digest("another item")]),
        dict(sealed_runs=0),
        dict(split_sha256=None),
    ],
)
def test_sealed_scope(tmp_path: Path, change: dict[str, Any]) -> None:
    obj = fixture(True)
    for key, value in change.items():
        target = obj["audit"] if key in p.Audit.model_fields else obj["metadata"]["heldout"]
        target[key] = value
    result = checked(tmp_path, obj)
    assert result.codes == ["CHECK_NOT_RUN"] and result.gaps


@pytest.mark.parametrize(
    "item,text",
    [
        ("hidden-42", "see hid\u200bden-42."),
        ("hidden-42", "hid\ufe0fden-42"),
        ("item.42", "saw item.42, ok"),
        ("item/42", '{"id":"item/42"}'),
        ("what is the capital", "what is\x0cthe capital"),
        ("what is the capital", "Q: What is\nthe  capital of X"),
    ],
)
@pytest.mark.parametrize("surface", ["prompts", "traces", "dev_data", "key"])
def test_sealed_leak(tmp_path: Path, item: str, text: str, surface: str) -> None:
    obj = fixture(True)
    obj["audit"]["sealed_ids"] = [item]
    if surface == "key":
        obj["corpus"]["registry"][text] = "Unused"
    else:
        obj["audit"][surface] = ["public", text]
    result = checked(tmp_path, obj)
    assert result.verdict == "REFUSED" and result.codes == ["HELDOUT_LEAK"]


@pytest.mark.parametrize("text", ["see hid\u200bden-42.", '{"id":"hidden-42"}', "at hidden-42, ok"])
@pytest.mark.parametrize("key", [True, False])
def test_digest_leak_is_refused(tmp_path: Path, text: str, key: bool) -> None:
    obj = fixture(True)
    obj["audit"].update(sealed_ids=[], sealed_digests=[digest("hidden-42")])
    if key:
        obj["corpus"]["registry"][text] = "Unused"
    else:
        obj["audit"]["traces"] = [text]
    result = checked(tmp_path, obj)
    assert result.verdict == "REFUSED" and "HELDOUT_LEAK" in result.codes


def test_sealed_contradiction(tmp_path: Path) -> None:
    obj = fixture(True)
    obj["metadata"]["heldout"]["status"] = "not_applicable"
    assert checked(tmp_path, obj).codes == ["HELDOUT_LEAK"]


def test_linear() -> None:
    line = "Result" + " " * 50000 + "[c]"
    start = time.process_time()
    assert p._report_line(line, {"c"})
    assert time.process_time() - start < 0.01


@pytest.mark.parametrize("invalid", [True, False])
def test_stop(tmp_path: Path, invalid: bool) -> None:
    path = tmp_path / "out"
    build(path, fixture())
    (path / "report.md").unlink()
    if invalid:
        f = path / p.MANIFEST
        f.write_bytes(f.read_bytes().replace(b"1.020", b"1.021"))
    assert p.verify_srps_bundle(path, trusted_publisher_keys=[], trusted_witness_keys=[]).codes == [
        p.INVALID if invalid else "UNTRUSTED_PUBLISHER"
    ]


@pytest.mark.parametrize("name", ["grim", "p_value", "citations", "lookup"])
def test_checks(tmp_path: Path, name: str) -> None:
    obj = fixture(True)
    obj["audit"]["checks"]["citations" if name == "lookup" else name] = dict(
        version="1", inputs=[D], result="lookup_failed" if name == "lookup" else "fail"
    )
    assert checked(tmp_path, obj).codes == [
        {"citations": "PHANTOM_CITATION", "lookup": "CITATION_LOOKUP_FAILED"}.get(
            name, p.UNSUPPORTED
        )
    ]


@pytest.mark.parametrize("bad", ["title", "sha256"])
def test_unused(tmp_path: Path, bad: str) -> None:
    obj = fixture(True)
    obj["corpus"]["sources"]["extra"] = dict(obj["corpus"]["sources"]["s"], study_id="two") | {
        bad: D
    }
    obj["corpus"]["registry"]["extra"] = "Study"
    for key in ("screened", "included"):
        obj["ledger"][key].append("extra")
    assert checked(tmp_path, obj).codes == ["PHANTOM_CITATION"]


def test_unused_failure(tmp_path: Path) -> None:
    obj = fixture(True)
    obj["receipts"].append(
        receipt(verdict="fail", metric_value=None, evidence_level=0).model_dump(mode="json")
    )
    assert checked(tmp_path, obj).codes == ["DEAD_ENDS_UNACCOUNTED"]


@pytest.mark.parametrize(
    "value",
    [
        "/mnt/a",
        "/opt/a",
        "/root",
        "/var/a",
        "/etc/a",
        "/tmp/a",
        "/workspace/a",
        "/data/b",
        "/srv/c",
        "test@example.org",
        "heart  rate 90",
        "heart\nrate 90",
        "heart\u200b rate 90",
        "resting HR 48 bpm",
        "my fasting glucose was 101 mg/dL",
        "participant slept 4h, diagnosed with ADHD",
        "SpO2 91%, ECG abnormal",
        "MRN 12345678",
        "page\x0cmy glucose was 90 in adults",
        "page 5\x0cmrn 123456",
        "page 5\x0bmrn 123456",
        "page 5\x1cmrn 123456",
        "page 5\x85mrn 123456",
        "SSN 123-45-6789",
        "weight 74 kg, BMI 23",
        "EEG alpha power subject 7",
        "call 303-555-0100",
    ],
)
def test_sensitive(tmp_path: Path, value: str) -> None:
    obj = fixture()
    obj["audit"].update(consent_receipt="x", prompts=[value])
    result = checked(tmp_path, obj)
    assert result.verdict == "REFUSED" and "SENSITIVE_CONTENT" in result.codes


def cite(obj: dict[str, Any], sid: str, **changes: Any) -> dict[str, Any]:
    """Add a source with its own study and text, and return a citation of it."""
    text = f"In {sid} the score increased"
    obj["corpus"]["sources"][sid] = (
        dict(obj["corpus"]["sources"]["s"], study_id=sid, text=text, sha256=digest(text)) | changes
    )
    obj["corpus"]["registry"][sid] = "Study"
    for key in ("screened", "included"):
        obj["ledger"][key].append(sid)
    return dict(source_id=sid, quote="increased", offset=text.index("increased"))


WITHHELD = p.Result(verdict="INCOMPLETE", codes=["CHECK_NOT_RUN"], gaps=[p.PRIVACY_GAP])


@pytest.mark.parametrize(
    "text",
    [
        "Mean heart rate fell by 4 bpm in 120 participants",
        "Heart rate variability rose in the pooled cohort. HRV was 42 ms on average",
        "The trial measured blood pressure in adults",
        "We enrolled 120 adults. Resting heart rate fell by 4 bpm",
    ],
)
def test_aggregate_literature_is_not_a_personal_record(tmp_path: Path, text: str) -> None:
    obj = fixture()
    obj["corpus"]["sources"]["s"].update(text=text, sha256=digest(text))
    obj["graph"]["claims"]["c"]["evidence"] = [dict(source_id="s", quote=text, offset=0)]
    obj["report"] = text.partition(".")[0] + " [c]"
    assert checked(tmp_path, obj) == WITHHELD


def test_personal_record_in_a_source_is_refused(tmp_path: Path) -> None:
    obj = fixture()
    text = "A cohort of 90 adults. My resting heart rate was 48"
    obj["corpus"]["sources"]["s"].update(text=text, sha256=digest(text))
    obj["graph"]["claims"]["c"]["evidence"] = [dict(source_id="s", quote="cohort", offset=2)]
    assert "SENSITIVE_CONTENT" in checked(tmp_path, obj).codes


@pytest.mark.parametrize("url", ["git@github.com:a/b.git", "https://example.org/home/x"])
def test_public_repo_urls(tmp_path: Path, url: str) -> None:
    obj = fixture(True)
    obj["harness"]["repo_url"] = url
    assert checked(tmp_path, obj).verdict == "VALID"


def test_email_scan_is_linear() -> None:
    for text in ("a." * 200_000, "a@" * 200_000, "a@" + "b" * 400_000):
        start = time.process_time()
        assert not p._email(text)
        assert time.process_time() - start < 2
    assert p._email("a." * 1000 + "b@example.org")


@pytest.mark.parametrize(
    "mode",
    ["ok", "one_study", "same_study", "same_text", "conflict", "weaker", "resolved", "circular"],
)
def test_consensus(tmp_path: Path, mode: str) -> None:
    obj = fixture()
    claim = obj["graph"]["claims"]["c"]
    claim["status"] = "consensus"
    if mode == "same_text":
        source = obj["corpus"]["sources"]["s"]
        cite(obj, "two", text=source["text"], sha256=source["sha256"])
        claim["evidence"].append(dict(claim["evidence"][0], source_id="two"))
    elif mode != "one_study":
        claim["evidence"].append(cite(obj, "two"))
    if mode == "same_study":
        obj["corpus"]["sources"]["two"]["study_id"] = " ONE"
    if mode in ("conflict", "weaker", "resolved", "circular"):
        against = cite(obj, "three") | dict(contradicts=True, certainty="moderate")
        if mode == "weaker":
            against["certainty"] = "low"
        elif mode != "conflict":
            by = "two" if mode == "resolved" else "three"
            against["resolution"] = dict(reason="larger replication", source_id=by)
        claim["evidence"].append(against)
    result = checked(tmp_path, obj)
    if mode in ("ok", "weaker", "resolved"):
        assert result == WITHHELD
    else:
        assert result.verdict == "REFUSED" and p.UNSUPPORTED in result.codes


@pytest.mark.parametrize("change", [dict(tier="animal"), dict(retracted=True), {}])
def test_resolving_study_must_fit_the_claim(tmp_path: Path, change: dict[str, Any]) -> None:
    obj = fixture()
    claim = obj["graph"]["claims"]["c"]
    claim["disclosures"] = ["by"]
    resolution = dict(reason="larger replication", source_id="by")
    claim["evidence"] += [
        cite(obj, "by", **change),
        cite(obj, "against") | dict(contradicts=True, resolution=resolution),
    ]
    result = checked(tmp_path, obj)
    assert (p.UNSUPPORTED in result.codes) if change else result == WITHHELD


def test_weak_contradiction_alone_supports_nothing(tmp_path: Path) -> None:
    obj = fixture()
    obj["graph"]["claims"]["c"]["evidence"][0].update(contradicts=True, certainty="low")
    assert p.UNSUPPORTED in checked(tmp_path, obj).codes


@pytest.mark.parametrize("prediction", ["repeat at n=200", None])
def test_frontier(tmp_path: Path, prediction: str | None) -> None:
    obj = fixture()
    claim = obj["graph"]["claims"]["c"]
    claim.update(status="frontier", prediction=prediction)
    claim["evidence"].append(dict(claim["evidence"][0], contradicts=True))
    result = checked(tmp_path, obj)
    assert (result == WITHHELD) if prediction else (p.UNSUPPORTED in result.codes)


def test_mixed_human_and_animal_support(tmp_path: Path) -> None:
    obj = fixture()
    obj["graph"]["claims"]["c"]["evidence"].append(cite(obj, "mouse", tier="animal"))
    assert checked(tmp_path, obj) == WITHHELD


@pytest.mark.parametrize("executable", [True, False])
@pytest.mark.parametrize("known", [True, False])
def test_recomputation(tmp_path: Path, executable: bool, known: bool) -> None:
    obj = fixture(executable)
    obj["harness"] = fixture(True)["harness"] | dict(recomputations={"x": D}, replicate_count=1)
    obj["graph"]["claims"]["d"] = dict(
        tier="computational",
        status="supported",
        evidence=[dict(recomputation_id="x" if known else "y")],
    )
    result = checked(tmp_path, obj)
    if known:
        assert result.verdict == "VALID" if executable else result == WITHHELD
    else:
        assert p.UNSUPPORTED in result.codes


def test_background_citations(tmp_path: Path) -> None:
    obj = fixture(True)
    edge = cite(obj, "method", tier="computational")
    obj["graph"]["claims"]["d"] = dict(tier="computational", status="supported", evidence=[edge])
    assert checked(tmp_path, obj).verdict == "VALID"
    obj = fixture(True)
    human = fixture()["graph"]["claims"]["c"]
    obj["graph"]["claims"]["d"] = human
    build(tmp_path / "human", obj)
    assert verify(tmp_path / "human") == WITHHELD


@pytest.mark.parametrize("count", [1, 2])
def test_replicate_count(tmp_path: Path, count: int) -> None:
    """The baseline run never counts as a replicate of the candidate."""
    obj = fixture(True)
    obj["harness"]["replicate_count"] = count
    obj["graph"]["claims"]["c"]["evidence"].append(
        dict(receipt_id=obj["audit"]["baseline_receipt_id"])
    )
    assert checked(tmp_path, obj).codes == ([] if count == 1 else [p.UNSUPPORTED])


@pytest.mark.parametrize(
    "blocks,unit,valid", [(2, "run", True), (1, "run", False), (2, None, False)]
)
def test_matched_blocks(tmp_path: Path, blocks: int, unit: str | None, valid: bool) -> None:
    obj = fixture(True)
    obj["graph"]["claims"]["c"].update(comparative=True, matched_blocks=blocks, analysis_unit=unit)
    assert checked(tmp_path, obj).codes == ([] if valid else [p.UNSUPPORTED])


@pytest.mark.parametrize(
    "executable,name",
    [
        (True, "baseline"),
        (True, "hostile_mutants"),
        (False, "blind_grader_1"),
        (False, "blind_grader_2"),
        (False, "disagreements"),
        (False, "citations"),
    ],
)
def test_required_checks(tmp_path: Path, executable: bool, name: str) -> None:
    obj = fixture(executable)
    del obj["audit"]["checks"][name]
    result = checked(tmp_path, obj)
    assert result.verdict == "INCOMPLETE" and "A required check is missing." in result.gaps


def test_check_inputs_name_the_published_files(tmp_path: Path) -> None:
    obj = fixture(True)
    obj["audit"]["checks"]["baseline"]["inputs"] = [obj["receipts"][0]["receipt_id"]]
    assert checked(tmp_path, obj).codes == ["CHECK_NOT_RUN"]
    obj = fixture(True)
    obj["audit"]["checks"]["sprite"] = dict(version="1", inputs=["9" * 64], result="pass")
    build(tmp_path / "unknown", obj)
    assert verify(tmp_path / "unknown").codes == ["CHECK_NOT_RUN"]


@pytest.mark.parametrize("mode", ["no_mutants", "no_receipt", "no_metric", "differs", "in_noise"])
def test_harness_evidence(tmp_path: Path, mode: str) -> None:
    obj = fixture(True)
    if mode == "no_mutants":
        obj["harness"]["hostile_mutants"] = []
    elif mode == "no_receipt":
        del obj["audit"]["baseline_receipt_id"]
        obj["receipts"].pop()
    elif mode == "no_metric":
        del obj["harness"]["baseline_metric"]
    else:
        obj["harness"].update(baseline_metric=0.6, noise_floor=0.2 if mode == "in_noise" else 0.01)
    result = checked(tmp_path, obj)
    if mode == "no_mutants":
        assert "The harness lock names no hostile mutants." in result.gaps
    else:
        assert result.codes == {"differs": [p.UNSUPPORTED], "in_noise": []}.get(
            mode, ["CHECK_NOT_RUN"]
        )


@pytest.mark.parametrize(
    "mode", ["one", "same_id", "same_family", "ungraded", "no_certainty", "hidden", "shown"]
)
def test_graders(tmp_path: Path, mode: str) -> None:
    obj = fixture()
    finish(obj)
    one, two = obj["audit"]["graders"]
    if mode == "one":
        obj["audit"]["graders"].pop()
    elif mode == "same_id":
        two["grader_id"] = one["grader_id"].upper()
    elif mode == "same_family":
        two["family"] = one["family"] + " "
    elif mode == "ungraded":
        two["judgements"] = {}
    elif mode == "no_certainty":
        obj["graph"]["claims"]["c"]["certainty"] = None
    else:
        two["judgements"] = {"c": dict(tier="human_effect", certainty="low", reason="small")}
        obj["audit"]["checks"]["disagreements"].update(result="flag", reason="certainty of c")
        if mode == "shown":
            obj["audit"]["disagreements"] = [
                dict(claim_id="c", field="certainty", note="n is small")
            ]
    result = checked(tmp_path, obj)
    if mode == "shown":
        assert result == WITHHELD
    elif mode == "hidden":
        assert p.UNSUPPORTED in result.codes
    else:
        assert result.verdict == "INCOMPLETE" and len(result.gaps) == 2


@pytest.mark.parametrize(
    "field,value,code", [("tier", "rct", "TIER_OVERREACH"), ("certainty", "high", p.UNSUPPORTED)]
)
def test_claim_exceeds_both_graders(tmp_path: Path, field: str, value: str, code: str) -> None:
    obj = fixture()
    obj["corpus"]["sources"]["s"]["tier"] = "rct"
    finish(obj)
    obj["graph"]["claims"]["c"][field] = value
    assert checked(tmp_path, obj).codes == ["CHECK_NOT_RUN", code]


@pytest.mark.parametrize("result", ["fail", "flag"])
@pytest.mark.parametrize("reason", ["edges a-b and b-a", None])
def test_citation_ring_flag_does_not_refuse(
    tmp_path: Path, result: str, reason: str | None
) -> None:
    obj = fixture(True)
    obj["audit"]["checks"]["citation_ring"] = dict(
        version="1", inputs=[D], result=result, reason=reason
    )
    assert checked(tmp_path, obj).verdict == ("VALID" if reason else "INCOMPLETE")


def test_study_deduplication(tmp_path: Path) -> None:
    obj = fixture()
    cite(obj, "preprint", study_id="one")
    assert p.UNSUPPORTED in checked(tmp_path, obj).codes


@pytest.mark.parametrize("field", ["search_strategy", "search_date", "exclusion_rules"])
def test_search_fields(tmp_path: Path, field: str) -> None:
    obj = fixture()
    del obj["corpus"][field]
    result = checked(tmp_path, obj)
    assert result.verdict == "INCOMPLETE" and len(result.gaps) == 2


def test_receipt_id_integrity(tmp_path: Path) -> None:
    """An unsigned field still breaks the receipt ID."""
    obj = fixture(True)
    obj["receipts"][0]["attempt_id"] = "9" * 64
    assert p.FORGED in checked(tmp_path, obj).codes


@pytest.mark.parametrize("outcome", ["promoted", "rejected"])
def test_failure_accounting(tmp_path: Path, outcome: str) -> None:
    obj = fixture(True)
    no = receipt(verdict="fail", metric_value=None, evidence_level=0)
    obj["receipts"].append(no.model_dump(mode="json"))
    account(obj, no, outcome)
    assert checked(tmp_path, obj).codes == ([] if outcome == "rejected" else [p.UNACCOUNTED])


def test_episode_names_an_absent_receipt(tmp_path: Path) -> None:
    obj = fixture(True)
    obj["ledger"]["episodes"]["e"]["receipts"] = ["9" * 64]
    assert checked(tmp_path, obj).codes == [p.UNACCOUNTED]


def test_null_result_is_publishable(tmp_path: Path) -> None:
    obj = fixture(True)
    no = receipt(verdict="fail", metric_value=None, evidence_level=0)
    obj["receipts"][0] = no.model_dump(mode="json")
    obj["graph"]["claims"]["c"].update(status="refuted", evidence=[dict(receipt_id=no.receipt_id)])
    obj["ledger"]["episodes"]["e"].update(outcome="rejected", receipts=[no.receipt_id])
    obj["ledger"]["totals"].update(promoted=0, rejected=1)
    assert checked(tmp_path, obj).verdict == "VALID"


def test_keys_paths(tmp_path: Path) -> None:
    path = tmp_path / "out"
    build(path, fixture(True))
    pub = " " + PUB.public_key_hex.upper() + " "
    assert (
        p.verify_srps_bundle(
            path, trusted_publisher_keys=pub, trusted_witness_keys=[WITNESS_KEY.public_key_hex]
        ).exit_code
        == 0
    )
    assert (
        p.FORGED
        in p.verify_srps_bundle(
            path,
            trusted_publisher_keys=[pub, WITNESS_KEY.public_key_hex.upper()],
            trusted_witness_keys=[WITNESS_KEY.public_key_hex],
        ).codes
    )
    assert verify(Path("../bundle")).exit_code == 4
    link = tmp_path / "link"
    link.symlink_to(path)
    assert verify(link).codes == [p.MISMATCH]


@pytest.mark.parametrize("location", ["report", "value", "key"])
@pytest.mark.parametrize(
    "text",
    [
        "pass\ufe0fword=hunter2secret",
        "sk\u034f-ant-1234567890abcdef",
        "ghp\u3164_1234567890123456",
        "pass\x00word=hunter2secret",
        "bob@\ufe0fexample.org",
        "sk\u200b-ant-1234567890abcdef",
        "ghp\u200b_1234567890123456",
        "pass\u200bword=hunter2secret",
        "\uff50assword=hunter2secret",
        "Bearer\u200b abcdef1234567890",
        "-----BEGIN PRI\u200bVATE KEY-----",
    ],
)
def test_unicode_credentials(tmp_path: Path, location: str, text: str) -> None:
    obj = fixture()
    if location == "report":
        obj["report"] = f"{text} [c]"
    elif location == "value":
        obj["audit"]["prompts"] = [text]
    else:
        obj["corpus"]["registry"][text] = "title"
    result = checked(tmp_path, obj)
    assert result.verdict == "REFUSED" and "SENSITIVE_CONTENT" in result.codes


@pytest.mark.parametrize("executable", [False, True])
@pytest.mark.parametrize(
    "key",
    ["\uff50assword", "pass\u200bword", r"pass\u0077ord", r"pass\u200bword", "\\" * 512 + "u0077"],
)
def test_unicode_credential_field(tmp_path: Path, key: str, executable: bool) -> None:
    obj = fixture(executable)
    obj["corpus"]["registry"][key] = "hunter2"
    result = checked(tmp_path, obj)
    assert result.verdict == "REFUSED" and "SENSITIVE_CONTENT" in result.codes


def test_single_witness_pin(tmp_path: Path) -> None:
    path = tmp_path / "out"
    build(path, fixture(True))
    result = p.verify_srps_bundle(
        path,
        trusted_publisher_keys=[PUB.public_key_hex],
        trusted_witness_keys=WITNESS_KEY.public_key_hex,
    )
    assert result.verdict == "VALID"


def test_hyphenated_disclosure(tmp_path: Path) -> None:
    obj = fixture(True)
    obj["audit"]["checks"]["p-value"] = dict(
        version="1", inputs=[D], result="fail", affected_claims=["c"]
    )
    obj["graph"]["claims"]["c"]["disclosures"] = ["p-value"]
    assert checked(tmp_path, obj).verdict == "VALID"
