"""Synthetic gradings with real commitments and real Ed25519 signatures. No real grades exist yet."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.telemetry import blind_grader_reconciler as mod
from swarmlab.telemetry.blind_grader_reconciler import (
    CERTAINTIES,
    EXIT,
    REPORT_FILES,
    Certainty,
    GraderPin,
    claim_set_sha256,
    cohen_kappa,
    commitment_sha256,
    parse_pin,
    reconcile,
    render,
    run,
    signing_message,
)

type Obj = dict[str, Any]
type Change = Callable[[Obj], object]

CLI = Path(__file__).resolve().parents[1] / "scripts/reconcile_blind_graders.py"
MODELS = {
    "grader-01": ("anthropic", "anthropic/claude-opus-5-6"),
    "grader-02": ("openai", "openai/gpt-6.3-astra"),
    "grader-03": ("google", "google/gemini-4-neon"),
    "grader-04": ("anthropic", "anthropic/claude-fable-5-2"),
}
KEYS = {name: keypair_from_seed(bytes([n]) * 32) for n, name in enumerate(MODELS, 1)}
CLAIMS = [
    {"claim_id": "claim-a", "statement": "The treatment lowers the score."},
    {"claim_id": "claim-b", "statement": "The effect lasts for a year."},
]
ALL_CODES = {
    "INPUT_MISSING": "INCOMPLETE",
    "CLAIM_SET_NOT_SUPPLIED": "INCOMPLETE",
    "PINNED_GRADER_MISSING": "INCOMPLETE",
    "PINNED_SIGNATURE_MISSING": "INCOMPLETE",
    "FAMILY_UNRESOLVED": "INCOMPLETE",
    "GRADER_MENTION_AMBIGUOUS": "INCOMPLETE",
    "INVALID_INPUT": "REFUSED",
    "SECRET_DETECTED": "REFUSED",
    "COMMITMENT_INVALID": "REFUSED",
    "SIGNATURE_INVALID": "REFUSED",
    "FAMILY_CONTRADICTION": "REFUSED",
    "CLAIM_SET_MISMATCH": "REFUSED",
    "SAME_FAMILY_SELF_GRADING": "REFUSED",
}


def pin(name: str) -> GraderPin:
    return GraderPin(name, MODELS[name][0], KEYS[name].public_key_hex)


PINS = [pin("grader-01"), pin("grader-02")]


def grade(claim: str, **changes: str) -> Obj:
    return {
        "claim_id": claim,
        "evidence_tier": "rct",
        "certainty": "moderate",
        "confounder_handling": "handled",
        "rationale": f"Two trials support {claim}.",
    } | changes


def draft(name: str, grades: list[Obj] | None = None) -> Obj:
    family, model = MODELS[name]
    return {
        "schema": mod.SUBMISSION_SCHEMA,
        "grader_id": name,
        "served_model": model,
        "model_family": family,
        "claim_set_sha256": claim_set_sha256(CLAIMS),
        "nonce_hex": name[-2:] * 32,
        "grades": grades or [grade("claim-a"), grade("claim-b")],
    }


def seal(body: Obj, key: str | None = None) -> Obj:
    """Commit and sign as an honest grader would, with ``key`` or the grader's own."""
    pair = KEYS[key or body["grader_id"]]
    body["commitment_sha256"] = commitment_sha256(body)
    body["signer_pubkey_hex"] = pair.public_key_hex
    body["signature_hex"] = pair.sign(signing_message(body)).hex()
    return body


def unsigned(body: Obj) -> Obj:
    return {k: v for k, v in body.items() if k not in ("signer_pubkey_hex", "signature_hex")}


def put(path: Path, value: object) -> Path:
    raw = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(raw)
    path.chmod(0o644)
    return path


class Case:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.claims: Path | None = put(root / "claims.json", claim_file(CLAIMS))
        self.paths = [
            put(root / "one.json", seal(draft("grader-01"))),
            put(root / "two.json", seal(draft("grader-02"))),
        ]

    def replace(self, index: int, value: object) -> None:
        put(self.paths[index], value)

    def add(self, value: object) -> None:
        self.paths.append(put(self.root / f"extra{len(self.paths)}.json", value))

    def report(self, pins: Sequence[GraderPin] = PINS) -> Obj:
        return reconcile(self.claims, self.paths, pins)


def claim_file(claims: list[dict[str, str]]) -> Obj:
    return {"schema": mod.CLAIM_SET_SCHEMA, "claims": claims}


@pytest.fixture
def case(tmp_path: Path) -> Case:
    return Case(tmp_path)


def reasons(report: Obj) -> set[tuple[str, str]]:
    return {(row["code"], row["reason"]) for row in report["findings"]}


def expect(report: Obj, verdict: str, *found: tuple[str, str]) -> None:
    assert (report["verdict"], reasons(report)) == (verdict, set(found))


# Verdicts


def test_honest_signed_graders_reconcile(case: Case) -> None:
    report = case.report()
    expect(report, "RECONCILED")
    assert [row["family_basis"] for row in report["graders"]] == ["caller_pin"] * 2
    assert all(row["consensus_eligible"] for row in report["comparison"]["claims"])


@pytest.mark.parametrize("field, value", [("evidence_tier", "animal"), ("certainty", "low")])
def test_any_tier_or_certainty_difference_stays_open(case: Case, field: str, value: str) -> None:
    grades = [grade("claim-a", **{field: value}, rationale="I disagree."), grade("claim-b")]
    case.replace(1, seal(draft("grader-02", grades)))
    report = case.report()
    expect(report, "DISAGREEMENT_OPEN")
    first, second = report["comparison"]["claims"]
    assert (first["state"], first["consensus_eligible"]) == ("DISAGREEMENT_OPEN", False)
    assert (second["state"], second["consensus_eligible"]) == ("AGREED", True)
    assert [row["rationale"] for row in first["grades"]] == [
        "Two trials support claim-a.",
        "I disagree.",
    ]
    assert [row[field] for row in first["grades"]][1] == value
    markdown = render(report)["GRADER_RECONCILIATION.md"].decode()
    assert "Two trials support claim-a." in markdown and "I disagree." in markdown
    assert markdown.index("`claim-a`: DISAGREEMENT_OPEN") < markdown.index("`claim-b`: AGREED")


def test_confounder_difference_is_shown_but_agreed(case: Case) -> None:
    grades = [grade("claim-a", confounder_handling="not_handled"), grade("claim-b")]
    case.replace(1, seal(draft("grader-02", grades)))
    report = case.report()
    expect(report, "RECONCILED")
    row = report["comparison"]["claims"][0]
    assert row["state"] == "AGREED" and row["confounder_handling_agrees"] is False
    assert b"differ on confounder handling" in render(report)["GRADER_RECONCILIATION.md"]


def test_same_family_graders_still_count_one_by_one(case: Case) -> None:
    case.add(seal(draft("grader-04", [grade("claim-a", certainty="low"), grade("claim-b")])))
    report = case.report([*PINS, pin("grader-04")])
    expect(report, "DISAGREEMENT_OPEN")
    pairs = {tuple(row["graders"]): row for row in report["comparison"]["pairs"]}
    assert len(pairs) == 3
    assert pairs["grader-01", "grader-04"]["cross_family"] is False
    assert pairs["grader-01", "grader-02"]["cross_family"] is True


def test_verdict_order_and_every_code() -> None:
    for code, verdict in ALL_CODES.items():
        assert mod._verdict([mod.Finding(code, "x")], 1) == verdict
    both = [mod.Finding("INPUT_MISSING", "x"), mod.Finding("INVALID_INPUT", "x")]
    assert mod._verdict(both, 1) == mod._verdict(both[::-1], 0) == "REFUSED"
    assert mod._verdict([], 1) == "DISAGREEMENT_OPEN"
    assert mod._verdict([], 0) == "RECONCILED"
    assert mod._verdict([mod.Finding("NEW_CODE", "x")], 0) == "REFUSED"
    assert EXIT == {"RECONCILED": 0, "REFUSED": 1, "INCOMPLETE": 2, "DISAGREEMENT_OPEN": 2}


def test_missing_file_does_not_hide_a_refusal(case: Case) -> None:
    case.paths.append(case.root / "absent.json")
    expect(case.report(), "INCOMPLETE", ("INPUT_MISSING", "file_not_found"))
    body = seal(draft("grader-02"))
    body["grades"][0]["certainty"] = "high"
    case.replace(1, body)
    report = case.report()
    assert report["verdict"] == "REFUSED"
    assert ("INPUT_MISSING", "file_not_found") in reasons(report)
    assert ("COMMITMENT_INVALID", "commitment_does_not_match_content") in reasons(report)


def test_incomplete_outranks_disagreement_and_blocks_eligibility(case: Case) -> None:
    grades = [grade("claim-a", certainty="low"), grade("claim-b")]
    case.replace(1, unsigned(seal(draft("grader-02", grades))))
    report = case.report()
    expect(report, "INCOMPLETE", ("PINNED_SIGNATURE_MISSING", "submission_not_signed"))
    assert report["comparison"]["claims_disagreement_open"] == 1
    assert not any(row["consensus_eligible"] for row in report["comparison"]["claims"])


# Families, signatures and pins


def test_unsigned_or_unpinned_is_at_most_incomplete(case: Case) -> None:
    report = case.report([])
    expect(report, "INCOMPLETE", ("PINNED_SIGNATURE_MISSING", "no_pin_for_grader"))
    assert {row["family_basis"] for row in report["graders"]} == {"submitter_statement"}
    case.replace(0, unsigned(seal(draft("grader-01"))))
    expect(case.report(), "INCOMPLETE", ("PINNED_SIGNATURE_MISSING", "submission_not_signed"))


def test_one_family_is_refused_and_two_pass(case: Case) -> None:
    case.replace(1, seal(draft("grader-04")))
    pins = [pin("grader-01"), pin("grader-04")]
    fewer = ("SAME_FAMILY_SELF_GRADING", "fewer_than_two_families")
    expect(case.report(pins), "REFUSED", fewer)
    case.add(seal(draft("grader-02")))
    expect(case.report([*pins, pin("grader-02")]), "RECONCILED")
    # The missing grader could have been the second family.
    case.paths.pop()
    missing = ("PINNED_GRADER_MISSING", "no_validated_submission_for_pin")
    expect(case.report([*pins, pin("grader-02")]), "INCOMPLETE", missing)


def test_single_submission_is_refused(case: Case) -> None:
    case.paths.pop()
    fewer = ("SAME_FAMILY_SELF_GRADING", "fewer_than_two_families")
    expect(case.report(PINS[:1]), "REFUSED", fewer)


@pytest.mark.parametrize(
    "family, model, verdict, finding",
    [
        ("OpenAI", "gpt-oss-120b", "RECONCILED", None),
        ("openai", "openai/o3", "RECONCILED", None),
        ("openai", "o4-mini", "RECONCILED", None),
        ("openai", "o3-2025-04-16", "RECONCILED", None),
        ("openai", "foo/o3-mini", "RECONCILED", None),
        ("openai", "openrouter/openai/o4-mini-2025-04-16", "RECONCILED", None),
        # A host may serve the model of another maker, if the model name itself is clear.
        ("openai", "microsoft/gpt-6.3-astra", "RECONCILED", None),
        ("openai", "meta/o3", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "x-ai/o3", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "openai/meta/o3", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "o2", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "custom/o9", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "o1-deep-research", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "o9-preview-deep-research-0000-99-99", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "o3-2025-13-16", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "o3-merge", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "foo-o3", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "o30", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("openai", "claude-opus-5-6", "REFUSED", "FAMILY_CONTRADICTION"),
        ("anthropic", "openai/gpt-6.3-astra", "REFUSED", "FAMILY_CONTRADICTION"),
        # Both names agree with each other, but not with the pin.
        ("google", "google/gemini-4-neon", "REFUSED", "FAMILY_CONTRADICTION"),
        ("openai", "somebody/new-model-1", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        ("unknown", "gpt-6.3-astra", "INCOMPLETE", "FAMILY_UNRESOLVED"),
        # A name that fits two families is not resolved by guessing.
        ("openai", "gpt-qwen-merge", "INCOMPLETE", "FAMILY_UNRESOLVED"),
    ],
)
def test_family_must_fit_model_and_pin(
    case: Case, family: str, model: str, verdict: str, finding: str | None
) -> None:
    case.replace(1, seal(draft("grader-02") | {"model_family": family, "served_model": model}))
    report = case.report()
    assert report["verdict"] == verdict
    assert {code for code, _ in reasons(report)} == ({finding} if finding else set())


def test_unknown_family_is_not_shown_as_the_same_family(case: Case) -> None:
    def shown() -> tuple[object, str]:
        report = case.report()
        markdown = render(report)["GRADER_RECONCILIATION.md"].decode()
        (row,) = (x for x in markdown.splitlines() if x.startswith("| `grader-01`, `grader-02` |"))
        return report["comparison"]["pairs"][0]["cross_family"], row.split(" | ")[1]

    assert shown() == (True, "yes")
    case.replace(1, seal(draft("grader-02") | {"served_model": "new-model-1"}))
    assert shown() == (None, "unknown")


def test_both_reports_state_the_limits(case: Case) -> None:
    for pins in (PINS, []):
        for data in render(case.report(pins)).values():
            assert b"Nothing in this repository writes the input formats." in data
            assert b"unsigned, or signed without a key pinned by the caller" in data
            assert b"reach at most INCOMPLETE" in data
            assert b"Model families come from name patterns and are not verified." in data
            assert b"Grader IDs that differ only in hyphens or case" in data


def test_family_names_do_not_overlap() -> None:
    names = [name for group in mod._FAMILIES.values() for name in group]
    assert len(names) == len(set(names))
    assert all(family in group for family, group in mod._FAMILIES.items())


def test_signature_rules(case: Case) -> None:
    good = seal(draft("grader-02"))
    wrong = "0" if good["signature_hex"][0] != "0" else "1"
    case.replace(1, good | {"signature_hex": wrong + good["signature_hex"][1:]})
    expect(case.report(), "REFUSED", ("SIGNATURE_INVALID", "signature_does_not_verify"))
    case.replace(1, seal(draft("grader-02"), key="grader-03"))
    expect(case.report(), "REFUSED", ("SIGNATURE_INVALID", "not_the_pinned_key"))
    for field in ("signer_pubkey_hex", "signature_hex"):
        case.replace(1, {k: v for k, v in good.items() if k != field})
        together = ("SIGNATURE_INVALID", "key_and_signature_must_come_together")
        expect(case.report(), "REFUSED", together)


ANSWER_CHANGES: list[Change] = [
    lambda b: b.update(served_model="openai/gpt-6.2-sol"),
    lambda b: b.update(model_family="gpt"),
    lambda b: b.update(nonce_hex="ab" * 32),
    lambda b: b["grades"][0].update(evidence_tier="animal"),
    lambda b: b["grades"][0].update(certainty="high"),
    lambda b: b["grades"][0].update(confounder_handling="not_handled"),
    lambda b: b["grades"][0].update(rationale="Changed later."),
]


@pytest.mark.parametrize("change", ANSWER_CHANGES)
def test_commitment_and_signature_cover_every_answer(case: Case, change: Change) -> None:
    commitment = ("COMMITMENT_INVALID", "commitment_does_not_match_content")
    signature = ("SIGNATURE_INVALID", "signature_does_not_verify")
    body = seal(draft("grader-02"))
    change(body)
    case.replace(1, body)
    expect(case.report(), "REFUSED", commitment, signature)
    # A new commitment alone does not repair the signature.
    body["commitment_sha256"] = commitment_sha256(body)
    case.replace(1, body)
    expect(case.report(), "REFUSED", signature)


def test_commitment_covers_each_field_alone() -> None:
    body = draft("grader-01")
    other = draft("grader-02", [grade("claim-a")]) | {"schema": "v2", "claim_set_sha256": "0" * 64}
    assert body.keys() == other.keys()
    for field in body:
        assert body[field] != other[field]
        assert commitment_sha256(body | {field: other[field]}) != commitment_sha256(body), field
    assert commitment_sha256(dict(body)) == commitment_sha256(body)


def test_fixed_vectors() -> None:
    """Written out by hand: domain, zero byte, sorted keys, no spaces, UTF-8 as it is."""
    claims = (
        b"swarmlab:blind-grading-claim-set:v1\0"
        b'[{"claim_id":"a","statement":"One \xc3\xa9."},{"claim_id":"b","statement":"Two."}]'
    )
    digest = "ab" * 32
    grades = (
        b'"grader_id":"grader-01","grades":['
        b'{"certainty":"low","claim_id":"a","confounder_handling":"handled","evidence_tier":"rct","rationale":"R1 \xc3\xa9"},'
        b'{"certainty":"high","claim_id":"b","confounder_handling":"not_assessed","evidence_tier":"animal","rationale":"R2"}],'
        b'"model_family":"openai","nonce_hex":"' + b"cd" * 32 + b'",'
        b'"schema":"swarmlab.blind-grading-submission.v1","served_model":"gpt-x"'
    )
    head = b'"claim_set_sha256":"' + digest.encode() + b'",'
    committed = b"swarmlab:blind-grading-commitment:v1\0{" + head + grades + b"}"
    body: Obj = {
        "schema": "swarmlab.blind-grading-submission.v1",
        "grader_id": "grader-01",
        "served_model": "gpt-x",
        "model_family": "openai",
        "claim_set_sha256": digest,
        "nonce_hex": "cd" * 32,
        "grades": [
            grade("b", evidence_tier="animal", certainty="high", confounder_handling="not_assessed")
            | {"rationale": "R2"},
            grade("a", certainty="low", rationale="R1 \u00e9"),
        ],
    }
    assert commitment_sha256(body) == hashlib.sha256(committed).hexdigest()
    signed = b"swarmlab:blind-grading-submission:v1\0{" + head
    signed += b'"commitment_sha256":"' + b"ef" * 32 + b'",' + grades
    signed += b',"signer_pubkey_hex":"' + b"12" * 32 + b'"}'
    sealed = body | {"commitment_sha256": "ef" * 32, "signer_pubkey_hex": "12" * 32}
    assert signing_message(sealed | {"signature_hex": "34" * 64}) == signed
    rows = [dict(claim_id="b", statement="Two."), dict(claim_id="a", statement="One \u00e9.")]
    assert claim_set_sha256(rows) == hashlib.sha256(claims).hexdigest()


# Collisions and leaks


def test_two_submissions_under_one_key_are_not_two_graders(case: Case) -> None:
    case.replace(1, seal(draft("grader-02"), key="grader-01"))
    collision = ("SAME_FAMILY_SELF_GRADING", "signer_key_collision")
    unpinned = ("PINNED_SIGNATURE_MISSING", "no_pin_for_grader")
    expect(case.report([]), "REFUSED", collision, unpinned)


def test_identity_collisions(case: Case) -> None:
    case.add(
        seal(
            draft("grader-02") | {"grader_id": "GRADER-02", "nonce_hex": "ab" * 32}, key="grader-03"
        )
    )
    assert ("SAME_FAMILY_SELF_GRADING", "grader_id_collision") in reasons(case.report())
    case.paths.pop()
    case.replace(1, seal(draft("grader-02") | {"nonce_hex": "01" * 32}))
    expect(case.report(), "REFUSED", ("SAME_FAMILY_SELF_GRADING", "nonce_collision"))
    body = seal(draft("grader-02"))
    body["commitment_sha256"] = seal(draft("grader-01"))["commitment_sha256"]
    case.replace(1, body)
    assert ("SAME_FAMILY_SELF_GRADING", "commitment_collision") in reasons(case.report())


COMMITMENT = seal(draft("grader-01"))["commitment_sha256"]
DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d"


@pytest.mark.parametrize(
    "text, reason",
    [
        ("As grader-01 says, two trials.", "leaks_other_grader_id"),
        ("As GRADER-01 says.", "leaks_other_grader_id"),
        ("\u6211\u540c\u610fgrader-01\u7684\u5224\u65ad\u3002", "leaks_other_grader_id"),
        ("\u8a55\u4fa1\u306fgrader-01\u3068\u540c\u3058\u3002", "leaks_other_grader_id"),
        ("\u6211\u662fgrader-02\u3002", None),
        ("\u6211\u540c\u610fgrader-012\u7684\u5224\u65ad\u3002", None),
        ("As gra\u200bder-01 says.", "leaks_other_grader_id"),
        ("As\u200bgrader-01\u200bsays.", "leaks_other_grader_id"),
        ("As \uff47\uff52\uff41\uff44\uff45\uff52-01 says.", "leaks_other_grader_id"),
        *((f"As grader{dash}01 says.", "leaks_other_grader_id") for dash in DASHES),
        *((f"I, grader{dash}02, agree.", None) for dash in DASHES),
        ("As gra\u00adder\u201101 says.", "leaks_other_grader_id"),
        ("As grader\u00ad01 says.", "leaks_other_grader_id"),
        ("As grader-\u200b\u200d\u206001 says.", "leaks_other_grader_id"),
        # Invisible characters around the ID and inside it at the same time.
        ("As\u200bgra\u200bder-01\u200bsays.", "leaks_other_grader_id"),
        ("As gra\u00adder\u201102 I agree.", None),
        ("As grader\u2011012 says.", None),
        ("As xgrader-01 says.", None),
        ("As xgrader\u201101 says.", None),
        ("As grader 01 says.", None),
        (
            "Small \u2013 5\u201310 points \u2014 or \u22122, in long\u2011term co\u00adhorts 01\u201302.",
            None,
        ),
        (f"See {COMMITMENT[:6]}\u00ad{COMMITMENT[6:12]}.", "leaks_other_grader_digest"),
        (f"See\u200b{COMMITMENT[:6]}\u200b{COMMITMENT[6:12]}\u2013x.", "leaks_other_grader_digest"),
        (f"See {COMMITMENT}.", "leaks_other_grader_digest"),
        (f"See {COMMITMENT[:12].upper()}.", "leaks_other_grader_digest"),
        (f"See {'01' * 32}.", "leaks_other_grader_digest"),
        (f"See f{COMMITMENT[20:32]}f.", "leaks_other_grader_digest"),
        (f"See {COMMITMENT[:11]}.", None),
        # 11 matching digits inside a longer run are still one short.
        (f"See {COMMITMENT[:11]}{'0' if COMMITMENT[11] != '0' else '1'}.", None),
        (f"My own nonce is {'02' * 32}.", None),
        ("As grader-02 I see two trials.", None),
        ("As grader-012 says.", None),
        ("Two trials, 000000000000 withdrawals.", None),
    ],
)
def test_leaks_of_another_grader(case: Case, text: str, reason: str | None) -> None:
    case.replace(1, seal(draft("grader-02", [grade("claim-a", rationale=text), grade("claim-b")])))
    if reason:
        expect(case.report(), "REFUSED", ("SAME_FAMILY_SELF_GRADING", reason))
    else:
        expect(case.report(), "RECONCILED")


def test_longest_id_wins_with_typographic_dashes(case: Case) -> None:
    # "grader-02.b" names itself, although it contains the ID of grader-02.
    long = pin("grader-03")
    pins = [*PINS, GraderPin("grader-02.b", long.family, long.pubkey_hex)]
    for text, verdict in (
        ("I, grader\u201102\u200b.b, agree.", "RECONCILED"),
        ("As grader\u201102 says.", "REFUSED"),
    ):
        grades = [grade("claim-a", rationale=text), grade("claim-b")]
        body = seal(draft("grader-03", grades) | {"grader_id": "grader-02.b"}, key="grader-03")
        case.paths = [*case.paths[:2], put(case.root / "long.json", body)]
        assert case.report(pins)["verdict"] == verdict


AMBIGUOUS = ("SAME_FAMILY_SELF_GRADING", "ambiguous_grader_ids")


def rename(case: Case, names: Sequence[str], texts: Sequence[str] = ("", "")) -> list[GraderPin]:
    """Give the two graders other IDs, with their own keys and pins."""
    for index, (old, name, text) in enumerate(zip(MODELS, names, texts, strict=False)):
        first = grade("claim-a", rationale=text) if text else grade("claim-a")
        body = draft(old, [first, grade("claim-b")]) | {"grader_id": name}
        case.replace(index, seal(body, key=old))
    return [
        GraderPin(name, MODELS[old][0], KEYS[old].public_key_hex)
        for old, name in zip(MODELS, names, strict=False)
    ]


@pytest.mark.parametrize("names", [("grader01", "grader-01"), ("grader-01", "grader01")])
@pytest.mark.parametrize("writer", [0, 1])
@pytest.mark.parametrize("text", ["", "As grader\u200b01 says.", "I am grader\u200b01."])
def test_ambiguous_ids_are_refused(
    case: Case, names: tuple[str, str], writer: int, text: str
) -> None:
    pins = rename(case, names, (text, "") if writer == 0 else ("", text))
    report = case.report(pins)
    expect(report, "REFUSED", AMBIGUOUS)
    case.paths.reverse()
    assert render(case.report(pins[::-1])) == render(report)


@pytest.mark.parametrize(
    "names, ambiguous",
    [
        (("grader-01", "GRADER01"), True),
        (("grader-01", "grader--01"), True),
        (("gra-der01", "grader-01"), True),
        (("grader-01", "grader-01.b"), False),
        (("grader-01", "grader-012"), False),
        (("grader-01", "grader_01"), False),
        (("grader-01", "grader.01"), False),
    ],
)
def test_which_ids_are_ambiguous(case: Case, names: tuple[str, str], ambiguous: bool) -> None:
    for order in (names, names[::-1]):
        report = case.report(rename(case, order))
        if ambiguous:
            expect(report, "REFUSED", AMBIGUOUS)
        else:
            expect(report, "RECONCILED")


def test_ambiguous_ids_across_submissions_and_pins(case: Case) -> None:
    missing = ("PINNED_GRADER_MISSING", "no_validated_submission_for_pin")
    third = pin("grader-03")
    # A pin without a submission against a submission.
    near = GraderPin("grader01", third.family, third.pubkey_hex)
    expect(case.report([*PINS, near]), "REFUSED", AMBIGUOUS, missing)
    # Two pins, neither with a submission.
    fourth = pin("grader-04")
    pins = [
        GraderPin("grader05", third.family, third.pubkey_hex),
        GraderPin("grader-05", fourth.family, fourth.pubkey_hex),
    ]
    expect(case.report([*PINS, *pins]), "REFUSED", AMBIGUOUS, missing)
    expect(case.report([*PINS, pins[0]]), "INCOMPLETE", missing)
    # Two submissions without any pin.
    rename(case, ("grader01", "grader-01"))
    unpinned = ("PINNED_SIGNATURE_MISSING", "no_pin_for_grader")
    expect(case.report([]), "REFUSED", AMBIGUOUS, unpinned)


def test_a_submission_is_not_ambiguous_with_its_own_pin(case: Case) -> None:
    upper = [GraderPin(p.grader_id.upper(), p.family, p.pubkey_hex) for p in PINS]
    expect(case.report(upper), "RECONCILED")
    # The same ID twice is a collision, which has its own reason.
    case.replace(1, seal(draft("grader-02") | {"grader_id": "grader-01"}, key="grader-02"))
    found = reasons(case.report([]))
    assert ("SAME_FAMILY_SELF_GRADING", "grader_id_collision") in found and AMBIGUOUS not in found


UNCLEAR = ("GRADER_MENTION_AMBIGUOUS", "mention_fits_self_and_other_grader")
LEAK = ("SAME_FAMILY_SELF_GRADING", "leaks_other_grader_id")


@pytest.mark.parametrize(
    "names, text",
    [
        (("grader01", "grader-01-b"), "As grader\u200b01-b says."),
        (("grader01", "grader-01-b"), "As gra\u00adder\u200d01\u2011b says."),
        (("grader01", "grader-01-b"), "As grader\u200b01\u200bb says."),
        (("grader01-b", "grader-01"), "As grader\u200b01-b says."),
        # The invisible character stands for the hyphen, or ends or starts the shorter ID.
        (("grader-01", "grader-01-b"), "As grader-01\u200bb says."),
        (("grader-01", "lab-grader-01"), "As lab\u200bgrader-01 says."),
        (("grader-01", "grader-012"), "As grader-01\u200b2 says."),
        # Neither ID contains the other.
        (("alpha-graders", "graders-01"), "As alpha\u200bgraders-01 says."),
    ],
)
@pytest.mark.parametrize("writer", [0, 1])
def test_mention_that_fits_self_and_another_grader_is_incomplete(
    case: Case, names: tuple[str, str], text: str, writer: int
) -> None:
    pins = rename(case, names, (text, "") if writer == 0 else ("", text))
    report = case.report(pins)
    expect(report, "INCOMPLETE", UNCLEAR)
    assert [row["grader_id"] for row in report["findings"]] == [names[writer]]
    # The comparison is published, but no claim may be taken from it.
    assert not any(row["consensus_eligible"] for row in report["comparison"]["claims"])
    grades = report["comparison"]["claims"][0]["grades"]
    signed = next(row for row in grades if row["grader_id"] == names[writer])
    assert signed["rationale_original_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    case.paths.reverse()
    assert render(case.report(pins[::-1])) == render(report)


@pytest.mark.parametrize(
    "names, text, leaks",
    [
        (("grader01", "grader-01-b"), "", (False, False)),
        (("grader01", "grader-01-b"), "As grader01 says.", (False, True)),
        (("grader01", "grader-01-b"), "As grader-01-b says.", (True, False)),
        (("grader01", "grader-01-b"), "As grader\u201101\u2011b says.", (True, False)),
        # Visible text decides without an invisible character.
        (("grader01", "grader-01-b"), "As grader01-b says.", (False, True)),
        # An invisible character that only one ID explains.
        (("grader01", "grader-01-b"), "As grader\u200b01 says.", (False, True)),
        (("grader01", "grader-01-b"), "As gra\u200bder-01-b says.", (True, False)),
        (("grader01", "grader-01-b"), "As\u200bgrader-01-b\u200bsays.", (True, False)),
        # The longer ID reads the shorter one the same way, and its rest is visible.
        (("grader-01", "grader-01-b"), "As grader-01\u200b-b says.", (True, False)),
        (("grader-01", "grader-01-b"), "As grader\u200b01-b says.", (True, False)),
        (("grader-01", "grader-01.b"), "As grader\u200b01\u200b.b says.", (True, False)),
        (("grader-01", "grader-012"), "As grader\u200b012 says.", (True, False)),
        # Overlapping IDs in visible text: the first one counts, as before.
        (("alpha-graders", "graders-01"), "As alpha-graders-01 says.", (False, True)),
        (("grader-01", "lab-grader-01"), "As lab-\u200bgrader-01 says.", (True, False)),
        # The first ID is visible and counts in every reading. The mark is only in the other one.
        (("alpha-graders", "graders-01"), "alpha-graders-0\u200b1", (False, True)),
        (("alpha-graders", "graders-01"), "alpha-graders-\u200b01", (False, True)),
        (("alpha-graders", "graders-01"), "alpha-gra\u200bders-01", (False, True)),
        (("alpha-graders", "graders-01-b"), "alpha-graders-01\u200bb", (False, True)),
    ],
)
@pytest.mark.parametrize("writer", [0, 1])
def test_overlapping_ids_with_a_clear_mention(
    case: Case, names: tuple[str, str], text: str, leaks: tuple[bool, bool], writer: int
) -> None:
    pins = rename(case, names, (text, "") if writer == 0 else ("", text))
    if leaks[writer]:
        expect(case.report(pins), "REFUSED", LEAK)
    else:
        expect(case.report(pins), "RECONCILED")


def test_clear_mention_that_overlaps_keeps_the_signed_text(case: Case) -> None:
    names, text = ("alpha-graders", "graders-01"), "alpha-graders-0\u200b1"
    report = case.report(rename(case, names, (text, "")))
    expect(report, "RECONCILED")
    row = report["comparison"]["claims"][0]["grades"][0]
    assert row["rationale"] == "alpha-graders-0[U+200B]1"
    assert row["rationale_original_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    # It does not hide an unclear mention, and for the other writer it still refuses.
    both = f"{text} alpha\u200bgraders-01"
    expect(case.report(rename(case, names, (both, ""))), "INCOMPLETE", UNCLEAR)
    expect(case.report(rename(case, names, ("", both))), "REFUSED", UNCLEAR, LEAK)


@pytest.mark.parametrize("bridge", [False, True])
def test_clear_self_mention_does_not_excuse_a_leak_after_it(case: Case, bridge: bool) -> None:
    # The third ID overlaps both mentions, but it changes neither of them.
    text = "grader-01-b-grader\u200b02"
    pins = rename(case, ("grader-01-b", "grader02"), (text, ""))
    if bridge:
        third = draft("grader-03") | {"grader_id": "b-grader-02"}
        case.add(seal(third, key="grader-03"))
        pins.append(GraderPin("b-grader-02", MODELS["grader-03"][0], pin("grader-03").pubkey_hex))
    expect(case.report(pins), "REFUSED", LEAK)


def test_thousands_of_marks_are_read_side_by_side(case: Case) -> None:
    # There are far too many readings to try them one by one.
    names, text = ("aaaaaaa-a", "aaaaaaa-a-a"), "aaaaaaa" + "\u200ba" * 3996
    assert 7990 < len(text) <= mod.MAX_TEXT
    for texts in ((text, ""), ("", text)):
        expect(case.report(rename(case, names, texts)), "INCOMPLETE", UNCLEAR)


def test_ambiguous_mention_keeps_the_verdict_order(case: Case) -> None:
    names, unclear = ("grader01", "grader-01-b"), "As grader\u200b01-b says."
    # A clear mention next to it still refuses.
    pins = rename(case, names, ("", f"{unclear} As grader01 says."))
    expect(case.report(pins), "REFUSED", UNCLEAR, LEAK)
    # An open disagreement does not hide the ambiguity.
    pins = rename(case, names, ("", unclear))
    grades = [grade("claim-a", certainty="low"), grade("claim-b")]
    body = seal(draft("grader-01", grades) | {"grader_id": "grader01"}, key="grader-01")
    case.replace(0, body)
    expect(case.report(pins), "INCOMPLETE", UNCLEAR)
    # Any other refusal still wins.
    case.replace(0, body | {"nonce_hex": "ab" * 32})
    report = case.report(pins)
    assert report["verdict"] == "REFUSED" and UNCLEAR in reasons(report)


def test_mention_of_one_of_two_other_graders_is_a_leak(case: Case) -> None:
    # Which one is unclear, but it is not the writer.
    pins = rename(case, ("grader01", "grader-01-b"))
    grades = [grade("claim-a", rationale="As grader\u200b01-b says."), grade("claim-b")]
    case.add(seal(draft("grader-03", grades)))
    expect(case.report([*pins, pin("grader-03")]), "REFUSED", LEAK)


def test_ambiguous_mention_of_a_pinned_grader_without_submission(case: Case) -> None:
    grades = [grade("claim-a", rationale="I am grader\u200b02-b."), grade("claim-b")]
    case.replace(1, seal(draft("grader-02", grades) | {"grader_id": "grader-02-b"}, "grader-02"))
    second, third = pin("grader-02"), pin("grader-03")
    pins = [
        PINS[0],
        GraderPin("grader-02-b", second.family, second.pubkey_hex),
        GraderPin("grader02", third.family, third.pubkey_hex),
    ]
    missing = ("PINNED_GRADER_MISSING", "no_validated_submission_for_pin")
    expect(case.report(pins), "INCOMPLETE", UNCLEAR, missing)


def test_search_does_not_change_the_published_text(case: Case) -> None:
    text = "I, grader\u201102, saw 5\u201310 points, \u22122 in one trial."
    case.replace(1, seal(draft("grader-02", [grade("claim-a", rationale=text), grade("claim-b")])))
    row = case.report()["comparison"]["claims"][0]["grades"][1]
    assert (row["rationale"], row["rationale_replaced_characters"]) == (text, {})


@pytest.mark.parametrize("state", ["no path", "absent", "unreadable"])
@pytest.mark.parametrize(
    "text, reason",
    [
        ("As grader-03 says.", "leaks_other_grader_id"),
        ("As grader\u201103 says.", "leaks_other_grader_id"),
        (f"Signed by {KEYS['grader-03'].public_key_hex}.", "leaks_other_grader_digest"),
        ("As grader-02 I see two trials.", None),
    ],
)
def test_leaks_of_a_pinned_grader_without_submission(
    case: Case, monkeypatch: pytest.MonkeyPatch, state: str, text: str, reason: str | None
) -> None:
    case.replace(1, seal(draft("grader-02", [grade("claim-a", rationale=text), grade("claim-b")])))
    found = {("PINNED_GRADER_MISSING", "no_validated_submission_for_pin")}
    if state == "absent":
        case.paths.append(case.root / "absent.json")
        found.add(("INPUT_MISSING", "file_not_found"))
    elif state == "unreadable":
        case.add(seal(draft("grader-03")))
        found.add(("INPUT_MISSING", "file_not_readable"))
        real, name = os.open, case.paths[-1].name

        def refuse(path: Any, *args: Any, **kwargs: Any) -> int:
            if path == name:
                raise PermissionError
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", refuse)
    if reason:
        found.add(("SAME_FAMILY_SELF_GRADING", reason))
    report = case.report([*PINS, pin("grader-03")])
    expect(report, "REFUSED" if reason else "INCOMPLETE", *found)


# Claim set


@pytest.mark.parametrize(
    "claims, reason",
    [
        (["claim-a"], "missing_claim_id"),
        (["claim-a", "claim-b", "claim-c"], "extra_claim_id"),
        (["claim-a", "claim-b", "claim-b"], "duplicate_claim_id"),
    ],
)
@pytest.mark.parametrize("supplied", [True, False])
def test_claims_must_match(case: Case, claims: list[str], reason: str, supplied: bool) -> None:
    case.replace(1, seal(draft("grader-02", [grade(name) for name in claims])))
    if not supplied:
        case.claims = None
    report = case.report()
    assert report["verdict"] == "REFUSED" and report["comparison"] is None
    found = {why for code, why in reasons(report) if code == "CLAIM_SET_MISMATCH"}
    # Without the claim set an extra claim of one grader is a missing one of the other.
    assert found == {reason if supplied or reason != "extra_claim_id" else "missing_claim_id"}


def test_claim_set_version_is_checked(case: Case) -> None:
    reworded = [CLAIMS[0], CLAIMS[1] | {"statement": "The effect lasts for two years."}]
    case.replace(1, seal(draft("grader-02") | {"claim_set_sha256": claim_set_sha256(reworded)}))
    expect(case.report(), "REFUSED", ("CLAIM_SET_MISMATCH", "claim_set_digest_differs"))
    case.claims = None
    report = case.report()
    assert ("CLAIM_SET_MISMATCH", "graders_used_different_claim_sets") in reasons(report)
    assert report["verdict"] == "REFUSED"


def test_claim_set_missing_or_ambiguous(case: Case) -> None:
    put(case.root / "claims.json", claim_file([*CLAIMS, CLAIMS[0]]))
    duplicate = ("CLAIM_SET_MISMATCH", "duplicate_claim_id_in_claim_set")
    expect(case.report(), "REFUSED", duplicate)
    case.claims = None
    report = case.report()
    expect(report, "INCOMPLETE", ("CLAIM_SET_NOT_SUPPLIED", "completeness_not_checkable"))
    assert "statement" not in report["comparison"]["claims"][0]


# Agreement


def test_kappa_hand_calculated() -> None:
    # Po = 3/4, Pe = (1*1 + 1*0 + 1*2 + 1*1)/16 = 1/4, so kappa = (1/2)/(3/4) = 2/3.
    # Linear: observed distance 1/12, expected (6 + 8 + 6)/(3*16) = 5/12, so 1 - 1/5 = 4/5.
    left: list[Certainty] = ["very_low", "low", "moderate", "high"]
    right: list[Certainty] = ["very_low", "moderate", "moderate", "high"]
    assert cohen_kappa(left, right) == Fraction(2, 3)
    assert cohen_kappa(left, right, linear=True) == Fraction(4, 5)


def test_kappa_matches_brute_force() -> None:
    rng = random.Random(46)
    degenerate = 0
    for _ in range(600):
        size = rng.randint(1, 9)
        scale: tuple[Certainty, ...] = tuple(rng.sample(CERTAINTIES, rng.randint(1, 4)))
        left: list[Certainty] = [rng.choice(scale) for _ in range(size)]
        right: list[Certainty] = [rng.choice(scale) for _ in range(size)]
        for linear in (False, True):

            def distance(a: Certainty, b: Certainty, linear: bool = linear) -> Fraction:
                gap = abs(CERTAINTIES.index(a) - CERTAINTIES.index(b))
                return Fraction(gap, 3) if linear else Fraction(min(gap, 1))

            # Every claim of one grader against every claim of the other, without marginals.
            seen = sum(distance(a, b) for a, b in zip(left, right, strict=True)) / Fraction(size)
            chance = sum(distance(a, b) for a in left for b in right) / Fraction(size * size)
            wanted = None if chance == 0 else 1 - seen / chance
            degenerate += wanted is None
            assert cohen_kappa(left, right, linear=linear) == wanted
    assert 0 < degenerate < 600


def test_kappa_zero_variance() -> None:
    high: list[Certainty] = ["high", "high"]
    for linear in (False, True):
        assert cohen_kappa(high, high, linear=linear) is None
        # One constant grader is not degenerate: expected agreement is below 1.
        assert cohen_kappa(high, ["high", "low"], linear=linear) == 0
        assert cohen_kappa(high, ["low", "low"], linear=linear) == 0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_report_shows_exact_rates_and_claim_count(case: Case) -> None:
    changed = [grade("claim-a", evidence_tier="animal", certainty="high"), grade("claim-b")]
    case.replace(1, seal(draft("grader-02", changed)))
    report = case.report()
    (pair,) = report["comparison"]["pairs"]
    assert (pair["claims"], pair["tier_agreement"], pair["certainty_agreement"]) == (
        2,
        "1/2",
        "1/2",
    )
    assert pair["certainty_kappa_unweighted"] == {"kappa": "0", "reason": None}
    case.replace(1, seal(draft("grader-02")))
    report = case.report()
    (pair,) = report["comparison"]["pairs"]
    assert pair["certainty_kappa_linear"] == {"kappa": None, "reason": "degenerate_marginals"}
    assert b"null: degenerate_marginals" in render(report)["GRADER_RECONCILIATION.md"]


def test_rounded_figures_never_reach_a_bound() -> None:
    assert mod._number("99999/100000") == "99999/100000 (0.9999, cut off)"
    assert mod._number("-1/3") == "-1/3 (-0.3333, cut off)"
    assert mod._number("1") == "1"


# Text


def test_rationale_is_kept_and_every_change_is_marked(case: Case) -> None:
    text = "Line one\n```\n# Fake\n<b>x</b> | \u202eevil\u2014 \x1b[31m\u200b\u200b"
    case.replace(1, seal(draft("grader-02", [grade("claim-a", rationale=text), grade("claim-b")])))
    report = case.report()
    row = report["comparison"]["claims"][0]["grades"][1]
    assert row["rationale"] == (
        "Line one\n```\n# Fake\n<b>x</b> | [U+202E]evil[U+2014] [U+001B][31m[U+200B][U+200B]"
    )
    assert row["rationale_replaced_characters"] == {
        "U+001B": 1,
        "U+200B": 2,
        "U+2014": 1,
        "U+202E": 1,
    }
    assert (
        row["rationale_original_sha256"]
        != report["comparison"]["claims"][1]["grades"][1]["rationale_original_sha256"]
    )
    markdown = render(report)["GRADER_RECONCILIATION.md"].decode()
    assert f"````text\n{row['rationale']}\n````" in markdown
    assert "U+200B x2" in markdown
    assert not any(mod._unsafe(ch) for ch in markdown)


def test_plain_text_is_published_verbatim(case: Case) -> None:
    text = "Größe: n = 12 😀 \u4e2d\u6587, p < 0.05 *not* certain." + "x" * 7000
    case.replace(1, seal(draft("grader-02", [grade("claim-a", rationale=text), grade("claim-b")])))
    row = case.report()["comparison"]["claims"][0]["grades"][1]
    assert (row["rationale"], row["rationale_replaced_characters"]) == (text, {})


HIDDEN_MARKS = [
    "\U0001d159",
    "\U0001d159\u200b",
    "\u2065",
    "\ufff0",
    "\U000e0080",
    "\ufff8",
    "\U000e0fff",
    "\U00013441",
    "\U00013442",
]


@pytest.mark.parametrize("mark", HIDDEN_MARKS, ids=ascii)
def test_hidden_marks_preserve_grader_checks(case: Case, mark: str) -> None:
    for shape in ("As gra{}der-01 says.", "As grader{}01 says.", "As grader-{}01 says."):
        test_leaks_of_another_grader(case, shape.format(mark), LEAK[1])
    key = KEYS["grader-01"].public_key_hex
    test_leaks_of_another_grader(
        case, f"See {key[:6]}{mark}{key[6:12]}.", "leaks_other_grader_digest"
    )
    pins = rename(case, ("grader01", "grader-01-b"), ("", f"As grader{mark}01-b says."))
    expect(case.report(pins), "INCOMPLETE", UNCLEAR)


def test_credentials_are_refused_and_not_repeated(case: Case) -> None:
    fake = "gh" + "p_" + "A1b2C3d4" * 4
    secret = ("SECRET_DETECTED", "credential_in_input")
    for text in (
        f"Found {fake}",
        *(f"Found {fake[:2]}{mark}{fake[2:]}" for mark in HIDDEN_MARKS),
        f"Found {fake[:2]}\u200b{fake[2:]}",
        # Full-width, right after a word and an invisible character.
        "Found\u200b" + "".join(chr(ord(ch) + 0xFEE0) for ch in fake),
        f"Found {fake[:9]}\ufe0f{fake[9:]}",
    ):
        case.replace(
            1, seal(draft("grader-02", [grade("claim-a", rationale=text), grade("claim-b")]))
        )
        report = case.report()
        assert report["verdict"] == "REFUSED" and secret in reasons(report)
        assert fake[4:9] not in json.dumps(report)


BLANKS = [
    *HIDDEN_MARKS,
    "  \U0001d159 \U0001d159  ",
    "\u200b \u3164\U0001d159\u2800\ufe0f",
    "",
    "   ",
    " \t\n ",
    "\u200b\u200d",
    "\u3164\u2800\ufe0f",
    "\u00a0\u0301",
    "\ue000",
]


@pytest.mark.parametrize("text", BLANKS, ids=ascii)
def test_text_without_a_visible_character_is_refused(case: Case, text: str) -> None:
    blank = [grade("claim-a", rationale=text), grade("claim-b")]
    case.replace(1, seal(draft("grader-02", blank)))
    report = case.report()
    assert report["verdict"] == "REFUSED"
    assert ("INVALID_INPUT", "invalid_rationale") in reasons(report)

    claims = [CLAIMS[0] | {"statement": text}, CLAIMS[1]]
    put(case.root / "claims.json", claim_file(claims))
    for index, name in enumerate(("grader-01", "grader-02")):
        case.replace(index, seal(draft(name) | {"claim_set_sha256": claim_set_sha256(claims)}))
    expect(case.report(), "REFUSED", ("INVALID_INPUT", "invalid_statement"))


@pytest.mark.parametrize(
    "text",
    [
        "  Two trials.\n\n\tBoth small.  ",
        "\u4e2d",
        "?",
        "\u2014",
        "5",
        "می‌شود",
        "क्‍ष",
        "👩‍🔬 ❤️",
        "\U0001d15f",
        "treat\U0001d159ment",
        "\U00013000\U00013441\U00013442",
    ],
)
def test_visible_text_passes_unchanged(case: Case, text: str) -> None:
    claims = [CLAIMS[0] | {"statement": text}, CLAIMS[1]]
    put(case.root / "claims.json", claim_file(claims))
    for index, name in enumerate(("grader-01", "grader-02")):
        body = draft(name, [grade("claim-a", rationale=text), grade("claim-b")])
        case.replace(index, seal(body | {"claim_set_sha256": claim_set_sha256(claims)}))
    report = case.report()
    expect(report, "RECONCILED")
    row = report["comparison"]["claims"][0]
    digest = hashlib.sha256(text.encode()).hexdigest()
    assert row["statement_original_sha256"] == digest
    assert row["grades"][0]["rationale_original_sha256"] == digest


def test_refused_report_repeats_no_input_text(case: Case) -> None:
    case.replace(1, seal(draft("grader-02", [grade("claim-a", rationale="MARKER-TEXT")])))
    report = case.report()
    assert report["verdict"] == "REFUSED"
    for data in render(report).values():
        assert b"MARKER" not in data and str(case.root).encode() not in data


# Files and JSON


@pytest.mark.parametrize(
    "raw, reason",
    [
        (b'{"MARKER": 1, "MARKER": 2}', "invalid_json"),
        (b'{"a": [{"MARKER": 1, "MARKER": 1}]}', "invalid_json"),
        (b'{"MARKER": NaN}', "invalid_json"),
        (b'{"MARKER": -Infinity}', "invalid_json"),
        (b'{"MARKER": 1e999}', "non_finite_number"),
        (b'{"MARKER": [-1e999]}', "non_finite_number"),
        (b"[" * 100_000, "invalid_json"),
        (b"[" * 17 + b"]" * 17, "nested_too_deeply"),
        (b"[" * 16 + b"]" * 16, "invalid_record"),
        (b'{"MARKER": "\\ud800"}', "invalid_unicode"),
        (b'{"MARKER": "\xff"}', "invalid_json"),
        (b"", "invalid_json"),
        (b"[]", "invalid_record"),
        (b" " * (mod.MAX_BYTES + 1), "file_too_large"),
        (b" " * mod.MAX_BYTES, "invalid_json"),
    ],
    ids=lambda value: value if isinstance(value, str) else f"{len(value)}-bytes",
)
@pytest.mark.parametrize("target", ["claims", "submission"])
def test_strict_json(case: Case, raw: bytes, reason: str, target: str) -> None:
    put(case.root / "claims.json" if target == "claims" else case.paths[1], raw)
    report = case.report()
    assert report["verdict"] == "REFUSED"
    assert reason in {why for code, why in reasons(report) if code == "INVALID_INPUT"}
    assert "MARKER" not in json.dumps(report)


SCHEMA_CHANGES: list[tuple[Change, str]] = [
    (lambda b: b["grades"][0].update(evidence_tier="primary_code"), "invalid_evidence_tier"),
    (lambda b: b["grades"][0].update(certainty="High"), "invalid_certainty"),
    (lambda b: b["grades"][0].update(certainty=None), "invalid_certainty"),
    (lambda b: b["grades"][0].update(confounder_handling=True), "invalid_confounder_handling"),
    (lambda b: b["grades"][0].pop("rationale"), "invalid_rationale"),
    (lambda b: b["grades"][0].update(rationale=""), "invalid_rationale"),
    (lambda b: b["grades"][0].update(rationale="x" * 8001), "invalid_rationale"),
    (lambda b: b["grades"][0].update(claim_id="a b"), "invalid_claim_id"),
    (lambda b: b.update(MARKER=1), "invalid_record"),
    (lambda b: b.update(schema="v2"), "invalid_schema"),
    (lambda b: b.update(grader_id="short-7"), "invalid_grader_id"),
    (lambda b: b.update(served_model="a|b"), "invalid_served_model"),
    (lambda b: b.update(nonce_hex="ab"), "invalid_nonce_hex"),
    (lambda b: b.update(grades=[]), "invalid_grades"),
    (lambda b: b.pop("commitment_sha256"), "invalid_commitment_sha256"),
]


@pytest.mark.parametrize("change, reason", SCHEMA_CHANGES)
def test_submission_schema(case: Case, change: Change, reason: str) -> None:
    body = seal(draft("grader-02"))
    change(body)
    case.replace(1, body)
    report = case.report()
    assert report["verdict"] == "REFUSED" and ("INVALID_INPUT", reason) in reasons(report)
    assert "MARKER" not in json.dumps(report)


def test_longest_allowed_rationale_passes(case: Case) -> None:
    grades = [grade("claim-a", rationale="x" * 8000), grade("claim-b")]
    case.replace(1, seal(draft("grader-02", grades)))
    expect(case.report(), "RECONCILED")


def test_unsafe_files_are_refused(case: Case) -> None:
    real = case.paths[1]
    link = case.root / "link.json"
    link.symlink_to(real)
    folder = case.root / "linked"
    folder.symlink_to(case.root)
    fifo = case.root / "fifo"
    os.mkfifo(fifo)
    for path in (
        link,
        folder / real.name,
        fifo,
        case.root,
        Path("/dev/null"),
        case.root / ".." / case.root.name / real.name,
    ):
        case.paths[1] = path
        report = case.report()
        assert report["verdict"] == "REFUSED", path
        assert {code for code, _ in reasons(report)} >= {"INVALID_INPUT"}, path


def test_limits_on_submissions_and_pins(case: Case) -> None:
    absent = case.root / "absent.json"
    case.paths += [absent] * (mod.MAX_SUBMISSIONS - 2)
    assert case.report()["verdict"] == "INCOMPLETE"
    case.paths.append(absent)
    with pytest.raises(ValueError):
        case.report()
    for pins in ([PINS[0]] * 2, [PINS[0], GraderPin("grader-02", "openai", PINS[0].pubkey_hex)]):
        with pytest.raises(ValueError):
            reconcile(case.claims, case.paths[:2], pins)


def test_invalid_file_leaves_its_pin_without_a_validated_submission(case: Case) -> None:
    case.replace(1, b"{}")
    found = reasons(case.report())
    assert ("PINNED_GRADER_MISSING", "no_validated_submission_for_pin") in found


def test_parse_pin() -> None:
    key = KEYS["grader-01"].public_key_hex
    assert parse_pin(f"grader-01:claude:{key}") == pin("grader-01")
    for bad in (
        "",
        "grader-01",
        f"grader-01:nobody:{key}",
        f"short:claude:{key}",
        f"grader-01:claude:{key[1:]}",
        f"grader-01:gpt-qwen:{key}",
    ):
        with pytest.raises(ValueError, match=r"^invalid grader pin$"):
            parse_pin(bad)


def test_every_pin_is_checked_before_it_can_be_published(case: Case) -> None:
    key = KEYS["grader-03"].public_key_hex
    fake = "gh" + "p_" + "A1b2C3d4" * 4
    bad = [
        GraderPin(fake, "google", key),
        GraderPin("grader`03\n# x", "google", key),
        GraderPin("grader-03\n", "google", key),
        GraderPin("short-7", "google", key),
        GraderPin("grader-03", "nobody", key),
        GraderPin("grader-03", "google", key.upper()),
        GraderPin("grader-03", "google", key[1:]),
    ]
    for wrong in bad:
        with pytest.raises(ValueError, match=r"^invalid grader pin$"):
            case.report([*PINS, wrong])
    with pytest.raises(ValueError, match=r"^invalid grader pin$"):
        parse_pin(f"{fake}:google:{key}")
    report = case.report([*PINS, GraderPin("grader-03", "google", key)])
    expect(report, "INCOMPLETE", ("PINNED_GRADER_MISSING", "no_validated_submission_for_pin"))


# Output


def test_order_does_not_change_the_bytes(case: Case) -> None:
    grades = [grade("claim-a", certainty="low"), grade("claim-b")]
    third = draft("grader-03", grades)
    case.replace(1, seal(draft("grader-02", grades)))
    case.add(seal(third))
    pins = [*PINS, pin("grader-03")]
    first = render(case.report(pins))
    put(case.root / "claims.json", claim_file(CLAIMS[::-1]))
    body = seal(draft("grader-02", grades))
    case.replace(1, dict(reversed((body | {"grades": body["grades"][::-1]}).items())))
    case.replace(0, seal(draft("grader-01", [grade("claim-b"), grade("claim-a")])))
    case.paths.reverse()
    assert render(case.report(pins[::-1])) == first
    # The sealed bytes do not depend on the order of the grades either.
    assert seal(third | {"grades": grades[::-1]})["signature_hex"] == seal(third)["signature_hex"]


def test_publishes_both_files_in_one_new_private_directory(case: Case) -> None:
    out = case.root / "out"
    assert run(case.claims, case.paths, out, PINS) == "RECONCILED"
    assert sorted(path.name for path in out.iterdir()) == sorted(REPORT_FILES)
    assert out.stat().st_mode & 0o777 == 0o700
    assert {path.name: path.read_bytes() for path in out.iterdir()} == render(case.report())
    before = {path.name: path.stat().st_mtime_ns for path in out.iterdir()}
    with pytest.raises(FileExistsError):
        run(case.claims, case.paths, out, PINS)
    assert before == {path.name: path.stat().st_mtime_ns for path in out.iterdir()}
    assert not list(case.root.glob(".blind-grading-*"))


def test_no_half_report_and_no_overwrite_in_a_race(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = case.root / "out"
    place = mod.atomic_place_new

    def raced(staging: Path, target: Path) -> None:
        assert sorted(path.name for path in staging.iterdir()) == sorted(REPORT_FILES)
        assert staging.stat().st_mode & 0o777 == 0o700
        out.mkdir()
        place(staging, target)

    monkeypatch.setattr(mod, "atomic_place_new", raced)
    with pytest.raises(OSError):
        run(case.claims, case.paths, out, PINS)
    assert list(out.iterdir()) == []


def test_output_parent_must_be_real(case: Case) -> None:
    (case.root / "linked").symlink_to(case.root)
    for out in (
        case.root / "linked" / "out",
        case.root / "absent" / "out",
        case.root / ".." / "out",
    ):
        with pytest.raises((OSError, ValueError)):
            run(case.claims, case.paths, out, PINS)


def cli(*args: object) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    command = [sys.executable, "-B", str(CLI), *map(str, args)]
    return subprocess.run(command, cwd="/", env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.slow
def test_cli_from_another_directory(case: Case) -> None:
    shown = cli("--help")
    assert shown.returncode == 0 and "INCOMPLETE" in shown.stdout
    assert "Choose distinctive grader IDs" in shown.stdout
    assert "before any file is read" in shown.stdout
    assert "only in hyphens or case" in shown.stdout
    keys = [f"--grader-key={p.grader_id}:{p.family}:{p.pubkey_hex}" for p in PINS]
    common = [*case.paths, "--claims", case.claims]

    def outcome(name: str, *args: object) -> tuple[int, str, str]:
        done = cli(*args, "--out-dir", case.root / name)
        return done.returncode, done.stdout, done.stderr

    assert outcome("ok", *common, *keys) == (0, "RECONCILED\n", "")
    assert outcome("bare", *common) == (2, "INCOMPLETE\n", "")
    case.replace(1, seal(draft("grader-02", [grade("claim-a", certainty="low"), grade("claim-b")])))
    assert outcome("open", *common, *keys) == (2, "DISAGREEMENT_OPEN\n", "")
    case.replace(1, b"{}")
    assert outcome("refused", *common, *keys) == (1, "REFUSED\n", "")
    for name in ("ok", "bare", "open", "refused"):
        assert sorted(path.name for path in (case.root / name).iterdir()) == sorted(REPORT_FILES)
    # A malformed pin comes before the refusal of a file.
    malformed = cli(*common, *keys, "--grader-key=MARKER", "--out-dir", case.root / "none")
    assert not (case.root / "none").exists()
    for bad in (malformed, cli("--MARKER"), cli(*common, "--out-dir", case.root / "ok")):
        assert bad.returncode == 4 and bad.stdout == ""
        assert "MARKER" not in bad.stderr and str(case.root) not in bad.stderr
