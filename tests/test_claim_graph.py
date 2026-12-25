"""Claim graph and living baseline. Every input is synthetic: nothing in the repo writes these files."""

import hashlib
import itertools
import json
import os
import random
import signal
import subprocess
import sys
import unicodedata
from collections.abc import Callable, Iterator
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from types import ModuleType, NoneType
from typing import Annotated, Any, Literal, TypeAliasType, get_args, get_origin, get_type_hints

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from swarmlab.contracts import canonical_json_bytes
from swarmlab.contracts.ed25519 import keypair_from_seed, verify
from swarmlab.telemetry import claim_graph as cg
from swarmlab.telemetry.research_pub_verifier import verify_publication

type Row = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/build_claim_graph.py"
SEED = bytes([7]) * 32
KEY = keypair_from_seed(SEED)
OTHER = keypair_from_seed(bytes([8]) * 32)
TIERS = (
    "computational",
    "mechanistic",
    "animal",
    "observational",
    "rct",
    "meta_analysis",
    "n_of_1_prediction",
)
STATUSES = (
    "consensus",
    "frontier",
    "refuted",
    "failed_replication",
    "unreplicated",
    "inconclusive",
    "withdrawn",
)
CERTAINTIES = ("very_low", "low", "moderate", "high")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def quote(source: str, locator: str = "p. 1") -> Row:
    return {
        "kind": "corpus_quote",
        "source_id": source,
        "locator": locator,
        "quote_sha256": sha(source + locator),
    }


def recomputed(ident: str) -> Row:
    return {"kind": "recomputation", "recomputation_id": ident}


def claim(ident: str, **changes: Any) -> Row:
    return {
        "claim_id": ident,
        "human_effect": True,
        "hypothesis": f"Hypothesis of {ident}",
        "mechanism": "Mechanism",
        "population_context": "Adults",
        "intervention": "Intervention",
        "comparator": "Placebo",
        "outcome": "Outcome",
        "time_horizon": "12 weeks",
        "effect": {"size": "not_reported", "unit": "d", "interval": "not_reported", "n": 40},
        "confounders": [{"name": "age", "handled": True}],
        "evidence_tier": "rct",
        "certainty": "moderate",
        "certainty_reasons": ["Small sample"],
        "status": "consensus",
    } | changes


def source(ident: str, **changes: Any) -> Row:
    row = {
        "source_id": ident,
        "canonical_locator": f"doi:10.1/{ident}",
        "content_sha256": sha("content " + ident),
        "evidence_tier": "rct",
        "human_subjects": True,
        "status": "active",
        "retraction_notice": None,
    } | changes
    if row["status"] == "retracted" and "retraction_notice" not in changes:
        row["retraction_notice"] = f"doi:10.1/{ident}.retraction"
    return row


def edge(ident: str, owner: str, relation: str, target: str, **changes: Any) -> Row:
    """Targets that start with ``s`` are sources, all others are claims."""
    is_source = target.startswith("s")
    adverse = relation in ("contradicts", "fails_to_replicate")
    return {
        "edge_id": ident,
        "claim_id": owner,
        "relation": relation,
        "evidence_kind": "source" if is_source else "claim",
        "evidence_id": target,
        "certainty": "moderate" if is_source and adverse else None,
        "pin": quote(target, ident) if is_source else recomputed("r-" + ident),
    } | changes


def resolution(ident: str, target: str, **changes: Any) -> Row:
    return {
        "resolution_id": ident,
        "edge_id": target,
        "reason": "Different dose",
        "pin": recomputed("re-" + ident),
    } | changes


class World:
    """The three input files. The default is an honest graph that is VALID."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.claims: list[Row] = [claim("c")]
        self.edges: list[Row] = [edge("e", "c", "supports", "s")]
        self.resolutions: list[Row] = []
        self.sources: list[Row] = [source("s")]
        self.seed = self.put("seed", SEED, 0o600)

    def put(self, name: str, data: bytes, mode: int = 0o644) -> Path:
        path = self.folder / name
        path.write_bytes(data)
        path.chmod(mode)
        return path

    def save(self) -> tuple[Path, Path, Path]:
        def put(name: str, **tables: list[Row]) -> Path:
            document = {"schema": f"swarmlab.claim-graph.{name}.v1", **tables}
            return self.put(f"{name}.json", json.dumps(document).encode())

        return (
            put("claims", claims=self.claims),
            put("evidence", edges=self.edges, resolutions=self.resolutions),
            put("sources", sources=self.sources),
        )

    def build(
        self,
        *,
        save: bool = True,
        sources_sha256: str | None = "actual",
        parent: cg.ParentPin | None = None,
        signing_seed: Path | None = Path("own"),
        tool: Any = cg,
    ) -> cg.Report:
        if save:
            self.save()
        claims, evidence, sources = (
            self.folder / f"{name}.json" for name in ("claims", "evidence", "sources")
        )
        if sources_sha256 == "actual":
            data = sources.read_bytes() if sources.is_file() else b""
            sources_sha256 = hashlib.sha256(data).hexdigest()
        return tool.build(
            claims,
            evidence,
            sources,
            sources_sha256=sources_sha256,
            parent=parent,
            signing_seed=self.seed if signing_seed == Path("own") else signing_seed,
        )

    def parent(self, report: cg.Report) -> cg.ParentPin:
        raw = report.files()[cg.GRAPH_FILE]
        path = self.put("parent.json", raw)
        return cg.ParentPin(path, hashlib.sha256(raw).hexdigest(), KEY.public_key)


@pytest.fixture
def world(tmp_path: Path) -> World:
    folder = tmp_path / "in"
    folder.mkdir()
    return World(folder)


def codes(report: cg.Report) -> set[str]:
    return {f["code"] for f in report.document["findings"]}


def outcome(report: cg.Report) -> tuple[str, set[str]]:
    return report.verdict, codes(report)


def claims_of(report: cg.Report) -> dict[str, Row]:
    return {row["claim_id"]: row for row in report.document["graph"]["claims"]}


VALID: tuple[str, set[str]] = ("VALID", set())


# --- Honest control, signature and determinism --------------------------------------------------


def test_honest_graph_is_valid_and_signed(world: World) -> None:
    report = world.build()
    assert outcome(report) == VALID
    document = report.document
    signature = bytes.fromhex(document["signature_hex"])
    unsigned = {k: v for k, v in document.items() if k != "signature_hex"}
    message = canonical_json_bytes(unsigned)
    # The exact domain, written out: a verifier in another language needs these bytes.
    assert verify(KEY.public_key, b"swarmlab:epistemic-claim-graph:v1\x00" + message, signature)
    assert not verify(KEY.public_key, message, signature)
    assert document["baseline_version"] == 1
    assert document["parent"]["state"] == "first baseline or parent not supplied"
    assert document["baseline_md_sha256"] == sha(report.markdown)
    assert claims_of(report)["c"]["reopened_by_retraction"] is None
    raw = report.files()[cg.GRAPH_FILE]
    assert cg.verify_baseline(raw, KEY.public_key) == document
    assert SEED.hex() not in raw.decode() + report.markdown


def test_every_signed_field_is_covered(world: World) -> None:
    document = world.build().document
    for name in document:
        if name == "signature_hex":
            continue
        changed = document | {name: "changed"}
        with pytest.raises(cg.ClaimGraphError):
            cg.verify_baseline(canonical_json_bytes(changed) + b"\n", KEY.public_key)
    # Same content in other bytes, a second key, and a signature by another key.
    with pytest.raises(cg.ClaimGraphError, match="INVALID_SIGNATURE"):
        cg.verify_baseline(json.dumps(document).encode(), KEY.public_key)
    with pytest.raises(cg.ClaimGraphError, match="WRONG_KEY"):
        cg.verify_baseline(canonical_json_bytes(document) + b"\n", OTHER.public_key)


def test_order_of_rows_changes_no_byte(world: World) -> None:
    world.claims = [claim("c"), claim("d"), claim("f", status="frontier")]
    world.sources = [source("s"), source("s2", status="retracted"), source("s3")]
    world.edges = [
        edge("e1", "c", "supports", "s"),
        edge("e2", "d", "supports", "s2"),
        edge("e3", "f", "supports", "d"),
        edge("e4", "f", "contradicts", "s3"),
        edge("e5", "c", "depends_on", "f"),
    ]
    world.resolutions = [resolution("r1", "e4"), resolution("r2", "e4")]
    expected = world.build().files()
    shuffle = random.Random(1).shuffle
    for _ in range(10):
        for table in (world.claims, world.edges, world.resolutions, world.sources):
            shuffle(table)
        assert world.build().files() == expected


@pytest.mark.parametrize("table", ["claims", "evidence", "sources"])
def test_input_digests_follow_the_content(world: World, table: str) -> None:
    before = world.build().document["input_content_sha256"]
    world.claims[0]["outcome"] = "Other" if table == "claims" else "Outcome"
    if table == "evidence":
        world.resolutions = []
        world.edges[0]["pin"] = quote("s", "p. 99")
    if table == "sources":
        world.sources[0]["status"] = "corrected"
    after = world.build().document["input_content_sha256"]
    assert {name for name in before if before[name] != after[name]} == {table}


# --- VALID needs a key and a pin ----------------------------------------------------------------


def test_without_a_signing_key_the_result_is_incomplete(world: World) -> None:
    report = world.build(signing_seed=None)
    assert outcome(report) == ("INCOMPLETE", {"SIGNING_KEY_NOT_SUPPLIED"})
    assert report.document["signature_hex"] is None
    assert report.document["graph"] is not None


@pytest.mark.parametrize(
    ("data", "mode", "good"),
    [
        (SEED, 0o600, True),
        (SEED, 0o400, True),
        (SEED.hex().encode(), 0o600, True),
        (SEED.hex().encode() + b"\n", 0o600, True),
        (SEED, 0o640, False),
        (SEED, 0o604, False),
        (SEED[:31], 0o600, False),
        (SEED + b"x", 0o600, False),
        (SEED.hex().encode()[:-1] + b"g", 0o600, False),
        (b"\xff" * 64, 0o600, False),
    ],
)
def test_seed_file(world: World, data: bytes, mode: int, good: bool) -> None:
    world.seed.unlink()
    report = world.build(signing_seed=world.put("other-seed", data, mode))
    assert outcome(report) == (VALID if good else ("INCOMPLETE", {"SIGNING_KEY_UNUSABLE"}))
    assert (report.document["signature_hex"] is not None) is good


def test_seed_file_missing_or_linked(world: World) -> None:
    link = world.folder / "link"
    link.symlink_to(world.seed)
    for path in (world.folder / "absent", link):
        assert outcome(world.build(signing_seed=path)) == ("INCOMPLETE", {"SIGNING_KEY_UNUSABLE"})


def test_sources_must_be_pinned(world: World) -> None:
    assert outcome(world.build(sources_sha256=None)) == ("INCOMPLETE", {"SOURCES_NOT_PINNED"})
    assert outcome(world.build(sources_sha256="0" * 64)) == ("REFUSED", {"SOURCES_DIGEST_MISMATCH"})


def test_refused_is_never_signed_and_publishes_no_graph(world: World) -> None:
    world.claims[0]["evidence_tier"] = "animal"
    report = world.build()
    assert report.verdict == "REFUSED"
    assert report.document["signature_hex"] is None
    assert report.document["graph"] is None
    assert "Signature: none" in report.markdown


@pytest.mark.parametrize("missing", ["evidence", "sources"])
def test_a_missing_file_does_not_hide_a_refusal(world: World, missing: str) -> None:
    world.save()
    (world.folder / f"{missing}.json").unlink()
    assert outcome(world.build(save=False)) == ("INCOMPLETE", {"INPUT_MISSING"})
    world.claims[0]["evidence_tier"] = "mechanistic"
    world.save()
    (world.folder / f"{missing}.json").unlink()
    report = world.build(save=False, signing_seed=None)
    assert report.verdict == "REFUSED"
    assert "TIER_OVERREACH" in codes(report)


# --- Tier ceiling -------------------------------------------------------------------------------

# Written out here and not taken from the module: may the tier carry consensus?
CONSENSUS_ALLOWED = {
    ("computational", True): False,
    ("mechanistic", True): False,
    ("animal", True): False,
    ("observational", True): True,
    ("rct", True): True,
    ("meta_analysis", True): True,
    ("n_of_1_prediction", True): False,
    ("computational", False): True,
    ("mechanistic", False): True,
    ("animal", False): True,
    ("observational", False): True,
    ("rct", False): True,
    ("meta_analysis", False): True,
    ("n_of_1_prediction", False): False,
}


@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("human", [True, False])
@pytest.mark.parametrize("tier", TIERS)
def test_every_cell_of_the_ceiling(world: World, tier: str, human: bool, status: str) -> None:
    world.claims = [claim("c", evidence_tier=tier, human_effect=human, status=status)]
    world.sources = [source("s", evidence_tier=tier, human_subjects=tier != "animal")]
    if status == "refuted":
        world.edges.append(edge("e2", "c", "contradicts", "s"))
    if status == "failed_replication":
        world.edges.append(edge("e2", "c", "fails_to_replicate", "s"))
    allowed = status != "consensus" or CONSENSUS_ALLOWED[tier, human]
    assert outcome(world.build()) == (VALID if allowed else ("REFUSED", {"TIER_OVERREACH"}))
    # The table alone decides this, without the rule about sources that studied humans.
    (world.folder / "sources.json").unlink()
    expected = {"INPUT_MISSING"} if allowed else {"INPUT_MISSING", "TIER_OVERREACH"}
    assert codes(world.build(save=False)) == expected


@pytest.mark.parametrize(
    ("tier", "code"),
    [
        ("animal", "TIER_OVERREACH"),
        ("mechanistic", "TIER_OVERREACH"),
        ("rct", "TIER_NOT_IN_EVIDENCE"),
        ("observational", "TIER_NOT_IN_EVIDENCE"),
    ],
)
def test_animal_plus_mechanistic_is_not_human_evidence(world: World, tier: str, code: str) -> None:
    world.claims[0]["evidence_tier"] = tier
    world.sources = [
        source("s", evidence_tier="animal", human_subjects=False),
        source("s2", evidence_tier="mechanistic"),
    ]
    world.edges.append(edge("e2", "c", "supports", "s2"))
    assert outcome(world.build()) == ("REFUSED", {code})


def test_a_human_claim_needs_a_source_of_its_tier_that_studied_humans(world: World) -> None:
    world.sources[0]["human_subjects"] = False
    assert outcome(world.build()) == ("REFUSED", {"TIER_OVERREACH"})
    # Humans in a source of another tier do not help.
    world.sources.append(source("s2", evidence_tier="mechanistic"))
    world.edges.append(edge("e2", "c", "supports", "s2"))
    assert outcome(world.build()) == ("REFUSED", {"TIER_OVERREACH"})
    world.sources.append(source("s3"))
    world.edges.append(edge("e3", "c", "supports", "s3"))
    assert outcome(world.build()) == VALID
    world.claims[0]["human_effect"] = False
    world.edges = world.edges[:1]
    assert outcome(world.build()) == VALID


def test_human_effect_is_required_and_never_guessed(world: World) -> None:
    del world.claims[0]["human_effect"]
    report = world.build()
    assert outcome(report) == ("REFUSED", {"MISSING_FIELD"})
    assert report.document["findings"][0]["field"] == "human_effect"
    world.claims[0]["human_effect"] = "true"
    assert outcome(world.build()) == ("REFUSED", {"INVALID_FIELD"})


def test_a_tier_reaches_through_claims_only_as_far_as_a_source(world: World) -> None:
    world.claims = [claim("c"), claim("d")]
    world.edges = [edge("e1", "c", "supports", "d"), edge("e2", "d", "supports", "s")]
    assert outcome(world.build()) == VALID
    # Two claims that support each other stand on nothing.
    world.edges[1] = edge("e2", "d", "supports", "c")
    assert outcome(world.build()) == ("REFUSED", {"TIER_NOT_IN_EVIDENCE"})
    # A premise is not support: its tier does not carry over.
    world.edges = [edge("e1", "c", "supports", "d"), edge("e2", "d", "depends_on", "s")]
    world.claims[1]["status"] = "inconclusive"
    assert outcome(world.build()) == ("REFUSED", {"TIER_NOT_IN_EVIDENCE"})


# --- Citations ----------------------------------------------------------------------------------


def test_uncited_and_unsupported_claims(world: World) -> None:
    world.claims.append(claim("d", status="inconclusive"))
    assert outcome(world.build()) == ("REFUSED", {"UNCITED_CLAIM"})
    world.edges.append(edge("e2", "d", "contradicts", "s"))
    assert outcome(world.build()) == VALID
    for status in ("consensus", "frontier", "unreplicated"):
        world.claims[1].update(status=status, certainty="high")
        assert outcome(world.build()) == (
            "REFUSED",
            {"UNSUPPORTED_CLAIM", "TIER_NOT_IN_EVIDENCE"},
        )


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"claim_id": "absent"}, "DANGLING_REFERENCE"),
        ({"evidence_id": "absent"}, "DANGLING_REFERENCE"),
        ({"pin": quote("absent")}, "DANGLING_REFERENCE"),
        ({"evidence_kind": "claim", "evidence_id": "absent"}, "DANGLING_REFERENCE"),
        ({"evidence_kind": "claim", "evidence_id": "c"}, "SELF_REFERENCE"),
        ({"pin": quote("s")}, "PIN_SOURCE_MISMATCH"),
        ({"pin": None}, "INVALID_FIELD"),
        ({"pin": {"kind": "url", "url": "x"}}, "INVALID_FIELD"),
        ({"pin": {"kind": "witness_receipt", "receipt_id": "short"}}, "INVALID_FIELD"),
        ({"certainty": "low"}, "INVALID_FIELD"),
        ({"relation": "contradicts"}, "INVALID_FIELD"),
        ({"relation": "mentions"}, "INVALID_FIELD"),
    ],
)
def test_broken_edges(world: World, change: Row, code: str) -> None:
    world.sources.append(source("s2"))
    world.edges.append(edge("e2", "c", "supports", "s2") | change)
    report = world.build()
    assert report.verdict == "REFUSED"
    assert code in codes(report)


def test_an_edge_without_a_pin_is_refused(world: World) -> None:
    del world.edges[0]["pin"]
    assert outcome(world.build()) == ("REFUSED", {"MISSING_FIELD"})


@pytest.mark.parametrize(
    "pin",
    [quote("s"), recomputed("run-1"), {"kind": "witness_receipt", "receipt_id": sha("receipt")}],
)
def test_all_three_kinds_of_pin_are_accepted(world: World, pin: Row) -> None:
    world.edges[0]["pin"] = pin
    assert outcome(world.build()) == VALID


def test_duplicates(world: World) -> None:
    world.edges.append(world.edges[0] | {"edge_id": "e2"})
    assert outcome(world.build()) == ("REFUSED", {"DUPLICATE_EDGE"})
    world.edges[1] = edge("e", "c", "replicates", "s")
    assert outcome(world.build()) == ("REFUSED", {"DUPLICATE_ID"})
    world.edges.pop()
    for field in ("content_sha256", "canonical_locator"):
        world.sources = [source("s"), source("s2")]
        assert outcome(world.build()) == VALID
        world.sources[1][field] = world.sources[0][field]
        assert outcome(world.build()) == ("REFUSED", {"DUPLICATE_SOURCE"})


# --- Contradictions -----------------------------------------------------------------------------


@pytest.mark.parametrize("relation", ["contradicts", "fails_to_replicate"])
@pytest.mark.parametrize("against", CERTAINTIES)
@pytest.mark.parametrize("own", CERTAINTIES)
def test_contradiction_gate_at_every_certainty(
    world: World, own: str, against: str, relation: str
) -> None:
    world.claims[0]["certainty"] = own
    world.edges.append(edge("e2", "c", relation, "s", certainty=against))
    blocked = ("REFUSED", {"UNRESOLVED_CONTRADICTION"})
    stronger = CERTAINTIES.index(against) >= CERTAINTIES.index(own)
    assert outcome(world.build()) == (blocked if stronger else VALID)
    world.claims[0]["status"] = "frontier"
    assert outcome(world.build()) == VALID


def test_a_contradiction_between_claims_counts_against_both(world: World) -> None:
    world.claims = [claim("c"), claim("d", status="frontier")]
    world.edges = [
        edge("e1", "c", "supports", "s"),
        edge("e2", "d", "supports", "s"),
        edge("e3", "d", "contradicts", "c"),
    ]
    report = world.build()
    assert outcome(report) == ("REFUSED", {"UNRESOLVED_CONTRADICTION"})
    assert report.document["findings"][0]["ids"] == ["c", "e3"]
    world.claims[1]["certainty"] = "low"
    assert outcome(world.build()) == VALID
    # A failed replication has a direction: it says nothing against the newer claim.
    world.claims = [claim("c"), claim("d", certainty="high")]
    world.edges[2] = edge("e3", "d", "fails_to_replicate", "c")
    assert outcome(world.build()) == VALID
    world.claims[1]["certainty"] = "moderate"
    assert world.build().document["findings"][0]["ids"] == ["d", "e3"]


def test_only_an_explicit_cited_resolution_resolves(world: World) -> None:
    blocked = ("REFUSED", {"UNRESOLVED_CONTRADICTION"})
    world.edges.append(edge("e2", "c", "contradicts", "s"))
    assert outcome(world.build()) == blocked
    world.resolutions = [resolution("r", "e2")]
    report = world.build()
    assert outcome(report) == VALID
    assert report.document["graph"]["edges"][1]["contradiction"] == "resolved"
    # The contradicting evidence cannot resolve itself.
    world.resolutions = [resolution("r", "e2", pin=world.edges[1]["pin"])]
    assert outcome(world.build()) == blocked
    # Nor can a quote from a retracted source.
    world.sources.append(source("s2"))
    world.resolutions = [resolution("r", "e2", pin=quote("s2"))]
    assert outcome(world.build()) == VALID
    world.sources[1] = source("s2", status="retracted")
    assert outcome(world.build()) == blocked


def test_the_same_quote_is_not_a_separate_resolution(world: World) -> None:
    blocked = ("REFUSED", {"UNRESOLVED_CONTRADICTION"})
    world.edges.append(edge("e2", "c", "contradicts", "s"))
    pin = world.edges[1]["pin"]
    for locator in ("e2 ", " e2", "e2\u00a0", "page 7"):
        world.resolutions = [resolution("r", "e2", pin=pin | {"locator": locator})]
        assert outcome(world.build()) == blocked
    # Honest: another quote from the same source, even at the same place.
    world.resolutions = [resolution("r", "e2", pin=pin | {"quote_sha256": sha("other words")})]
    report = world.build()
    assert outcome(report) == VALID
    # The same words in another source are another citation.
    world.sources.append(source("s2"))
    world.resolutions[0]["pin"] = pin | {"source_id": "s2"}
    assert outcome(world.build()) == VALID
    assert "Whether the reason is sound and the citation relevant is not checked" in report.markdown


def test_white_space_in_a_locator_makes_no_second_citation_or_source(world: World) -> None:
    world.edges[0]["pin"]["locator"] = "p.  1 "
    world.sources[0]["canonical_locator"] = " doi:10.1/s"
    graph = world.build().document["graph"]
    assert graph["edges"][0]["pin"]["locator"] == "p. 1"
    assert graph["sources"][0]["canonical_locator"] == "doi:10.1/s"
    world.edges.append(world.edges[0] | {"edge_id": "e2", "pin": quote("s", "p. 1")})
    world.edges[0]["pin"]["quote_sha256"] = world.edges[1]["pin"]["quote_sha256"]
    assert outcome(world.build()) == ("REFUSED", {"DUPLICATE_EDGE"})
    world.edges.pop()
    world.sources.append(source("s2", canonical_locator="doi:10.1/s  "))
    assert outcome(world.build()) == ("REFUSED", {"DUPLICATE_SOURCE"})


def test_resolutions_must_name_an_adverse_edge(world: World) -> None:
    world.resolutions = [resolution("r", "e")]
    assert outcome(world.build()) == ("REFUSED", {"NOTHING_TO_RESOLVE"})
    world.resolutions = [resolution("r", "absent")]
    assert outcome(world.build()) == ("REFUSED", {"DANGLING_REFERENCE"})
    world.edges.append(edge("e2", "c", "contradicts", "s", certainty="low"))
    world.resolutions = [resolution("r", "e2", pin=quote("absent"))]
    assert outcome(world.build()) == ("REFUSED", {"DANGLING_REFERENCE"})
    for missing in ("reason", "pin"):
        world.resolutions = [resolution("r", "e2")]
        del world.resolutions[0][missing]
        assert outcome(world.build()) == ("REFUSED", {"MISSING_FIELD"})


def test_a_retracted_contradiction_does_not_resolve_itself(world: World) -> None:
    world.sources.append(source("s2", status="retracted"))
    world.edges.append(edge("e2", "c", "contradicts", "s2"))
    assert outcome(world.build()) == ("REFUSED", {"UNRESOLVED_CONTRADICTION"})
    world.resolutions = [resolution("r", "e2")]
    report = world.build()
    assert outcome(report) == VALID
    assert claims_of(report)["c"]["reopened_by_retraction"] is None
    assert report.document["graph"]["other_edges_on_retracted_sources"] == ["e2"]


# --- Missing sources file -----------------------------------------------------------------------


def without_sources(world: World) -> cg.Report:
    world.save()[2].unlink()
    return world.build(save=False)


def test_an_unknown_source_status_does_not_prove_a_dead_end_mismatch(world: World) -> None:
    world.claims = [claim("c", status="refuted")]
    world.edges = [edge("a", "c", "contradicts", "s")]
    world.sources.append(source("s2", status="retracted"))
    world.resolutions = [resolution("r", "a", pin=quote("s2"))]
    assert outcome(world.build()) == VALID
    assert outcome(without_sources(world)) == ("INCOMPLETE", {"INPUT_MISSING"})
    # Proven without the sources: this resolution counts whatever they say.
    world.resolutions = [resolution("r", "a")]
    assert outcome(without_sources(world)) == ("REFUSED", {"INPUT_MISSING", "DEAD_END_MISMATCH"})


def test_an_unknown_source_status_does_not_prove_a_replication_attempt(world: World) -> None:
    world.claims = [claim("c", status="unreplicated")]
    world.edges.append(edge("e2", "c", "fails_to_replicate", "s"))
    world.sources.append(source("s2"))
    world.resolutions = [resolution("r", "e2", pin=quote("s2"))]
    assert outcome(world.build()) == VALID
    assert outcome(without_sources(world)) == ("INCOMPLETE", {"INPUT_MISSING"})
    world.resolutions = []
    assert outcome(without_sources(world)) == ("REFUSED", {"INPUT_MISSING", "DEAD_END_MISMATCH"})


def test_an_unknown_source_status_does_not_prove_or_hide_a_contradiction(world: World) -> None:
    world.edges.append(edge("e2", "c", "contradicts", "s"))
    world.sources.append(source("s2"))
    world.resolutions = [resolution("r", "e2", pin=quote("s2"))]
    assert outcome(world.build()) == VALID
    assert outcome(without_sources(world)) == ("INCOMPLETE", {"INPUT_MISSING"})
    for resolutions in ([], [resolution("r", "e2", pin=world.edges[1]["pin"])]):
        world.resolutions = resolutions
        assert outcome(without_sources(world)) == (
            "REFUSED",
            {"INPUT_MISSING", "UNRESOLVED_CONTRADICTION"},
        )


def test_a_circle_of_claims_is_refused_without_the_sources(world: World) -> None:
    world.claims = [claim("c"), claim("d")]
    world.edges = [edge("a", "c", "supports", "d"), edge("b", "d", "supports", "c")]
    assert outcome(world.build()) == ("REFUSED", {"TIER_NOT_IN_EVIDENCE"})
    report = without_sources(world)
    assert outcome(report) == ("REFUSED", {"INPUT_MISSING", "TIER_NOT_IN_EVIDENCE"})
    # One edge to a source may ground both, so nothing is proven.
    world.edges.append(edge("e", "d", "supports", "s"))
    assert outcome(world.build()) == VALID
    assert outcome(without_sources(world)) == ("INCOMPLETE", {"INPUT_MISSING"})


def test_without_sources_exactly_the_certain_faults_are_refused(world: World) -> None:
    """Compare with every sources file there could be: a fault is certain if all of them have it."""
    rng = random.Random(46)

    def faults(report: cg.Report) -> set[tuple[str, tuple[str, ...]]]:
        return {
            (f["code"], tuple(f["ids"]))
            for f in report.document["findings"]
            if f["severity"] == "refused"
        }

    kinds = [("rct", True), ("rct", False), ("animal", False)]
    options = [(*kind, status) for kind in kinds for status in ("active", "retracted")]
    relations = ("supports", "contradicts", "fails_to_replicate", "replicates", "depends_on")
    seen: set[str] = set()
    unproven = 0
    for _ in range(40):
        world.claims = [
            claim(i, status=rng.choice(STATUSES), evidence_tier=rng.choice(("rct", "animal")))
            for i in "abc"
        ]
        pairs = [(a, b) for a in "abc" for b in ("a", "b", "c", "s1", "s2") if a != b]
        world.edges = [
            edge(f"e{i}", a, rng.choice(relations), b)
            for i, (a, b) in enumerate(rng.sample(pairs, 6))
        ]
        adverse = [e["edge_id"] for e in world.edges if e["certainty"] or "fail" in e["relation"]]
        world.resolutions = [
            resolution(
                f"r{i}",
                target,
                pin=rng.choice([recomputed(f"x{i}"), quote("s1", "x"), quote("s2", "x")]),
            )
            for i, target in enumerate(adverse)
            if rng.random() < 0.8
        ]
        every: list[set[tuple[str, tuple[str, ...]]]] = []
        for chosen in itertools.product(options, repeat=2):
            world.sources = [
                source(f"s{n}", evidence_tier=tier, human_subjects=human, status=status)
                for n, (tier, human, status) in enumerate(chosen, 1)
            ]
            every.append(faults(world.build(signing_seed=None)))
        certain = set[tuple[str, tuple[str, ...]]].intersection(*every)
        assert faults(without_sources(world)) == certain
        seen |= {code for code, _ in certain}
        unproven += any(found - certain for found in every)
    assert {"DEAD_END_MISMATCH", "UNRESOLVED_CONTRADICTION", "TIER_NOT_IN_EVIDENCE"} <= seen
    assert unproven > 10


# --- Dead ends ----------------------------------------------------------------------------------

MISMATCH = ("REFUSED", {"DEAD_END_MISMATCH"})


@pytest.mark.parametrize(
    ("status", "relation", "expected"),
    [
        ("refuted", None, MISMATCH),
        ("refuted", "fails_to_replicate", MISMATCH),
        ("refuted", "contradicts", VALID),
        ("failed_replication", None, MISMATCH),
        ("failed_replication", "contradicts", MISMATCH),
        ("failed_replication", "fails_to_replicate", VALID),
        ("unreplicated", None, VALID),
        ("unreplicated", "contradicts", VALID),
        ("unreplicated", "replicates", MISMATCH),
        ("unreplicated", "fails_to_replicate", MISMATCH),
    ],
)
def test_dead_ends_need_their_own_evidence(
    world: World, status: str, relation: str | None, expected: tuple[str, set[str]]
) -> None:
    world.claims[0]["status"] = status
    if relation:
        world.edges.append(edge("e2", "c", relation, "s"))
    assert outcome(world.build()) == expected


def test_a_resolved_contradiction_no_longer_refutes(world: World) -> None:
    world.claims[0]["status"] = "refuted"
    world.edges.append(edge("e2", "c", "contradicts", "s"))
    world.resolutions = [resolution("r", "e2")]
    assert outcome(world.build()) == MISMATCH


def test_dead_ends_stay_distinct_in_every_output(world: World) -> None:
    world.claims = [claim(f"c-{status}", status=status) for status in STATUSES]
    world.edges = [
        edge(f"e{i}", row["claim_id"], "supports", "s") for i, row in enumerate(world.claims)
    ]
    world.edges += [
        edge("x1", "c-refuted", "contradicts", "s"),
        edge("x2", "c-failed_replication", "fails_to_replicate", "s"),
    ]
    report = world.build()
    assert outcome(report) == VALID
    assert report.document["graph"]["counts"]["status"] == dict.fromkeys(STATUSES, 1)
    for status in STATUSES:
        assert claims_of(report)[f"c-{status}"]["status"] == status
        assert f"| {status} | 1 | 1 |" in report.markdown
        assert f"- `c-{status}`: **{status}**;" in report.markdown


@pytest.mark.parametrize("relation", ["supports", "depends_on"])
@pytest.mark.parametrize("dead", ["refuted", "failed_replication", "withdrawn", "inconclusive"])
def test_consensus_cannot_rest_on_a_dead_claim(world: World, dead: str, relation: str) -> None:
    world.claims = [claim("a"), claim("b", status="frontier"), claim("c", status=dead)]
    world.edges = [
        edge("e1", "a", "supports", "s"),
        edge("e2", "a", "depends_on", "b"),
        edge("e3", "b", "supports", "s"),
        edge("e4", "b", relation, "c"),
        edge("e5", "c", "contradicts", "s"),
        edge("e6", "c", "fails_to_replicate", "s"),
    ]
    alive = dead == "inconclusive"
    assert outcome(world.build()) == (VALID if alive else ("REFUSED", {"DEAD_PREMISE"}))
    world.claims[0]["status"] = "frontier"
    assert outcome(world.build()) == VALID


# --- Retraction cascade -------------------------------------------------------------------------


def reopened(report: cg.Report) -> dict[str, list[str]]:
    return {
        ident: row["reopened_by_retraction"]["path_edge_ids"]
        for ident, row in claims_of(report).items()
        if row["reopened_by_retraction"] is not None
    }


def test_chain(world: World) -> None:
    world.claims = [claim(i) for i in "abcz"]
    world.sources = [source("s", status="retracted"), source("s2")]
    world.edges = [
        edge("e1", "a", "supports", "s"),
        edge("e2", "b", "supports", "a"),
        edge("e3", "c", "depends_on", "b"),
        edge("e4", "c", "supports", "s2"),
        edge("e5", "z", "supports", "s2"),
        edge("e6", "z", "replicates", "a"),
    ]
    report = world.build()
    assert outcome(report) == VALID
    assert reopened(report) == {"a": ["e1"], "b": ["e2", "e1"], "c": ["e3", "e2", "e1"]}
    row = claims_of(report)["c"]
    assert (row["status"], row["declared_status"]) == ("inconclusive", "consensus")
    # Independent support is named, but the claim is reopened all the same.
    assert row["reopened_by_retraction"] == {
        "retracted_source_id": "s",
        "retraction_notice": "doi:10.1/s.retraction",
        "path_edge_ids": ["e3", "e2", "e1"],
        "affected_edge_ids": ["e3"],
        "unaffected_support_edge_ids": ["e4"],
    }
    assert claims_of(report)["z"]["status"] == "consensus"
    counts = report.document["graph"]["counts"]
    assert counts["reopened_by_retraction"] == 3
    assert (counts["status"]["consensus"], counts["declared_status"]["consensus"]) == (1, 4)
    assert "`e3` then `e2` then `e1`" in report.markdown


@pytest.mark.parametrize("status", [s for s in STATUSES if s != "consensus"])
def test_a_retraction_flags_other_statuses_without_changing_them(world: World, status: str) -> None:
    world.claims[0]["status"] = status
    world.sources = [source("s", status="retracted"), source("s2")]
    world.edges += [
        edge("e2", "c", "contradicts", "s2"),
        *([edge("e3", "c", "fails_to_replicate", "s2")] if status == "failed_replication" else []),
    ]
    report = world.build()
    assert outcome(report) == VALID
    assert claims_of(report)["c"]["status"] == status
    assert reopened(report) == {"c": ["e"]}


@pytest.mark.parametrize("status", ["corrected", "expression_of_concern"])
def test_only_a_retraction_reopens(world: World, status: str) -> None:
    world.sources[0]["status"] = status
    assert reopened(world.build()) == {}


def test_diamond_takes_the_smallest_shortest_path(world: World) -> None:
    world.claims = [claim(i) for i in "abcd"]
    world.sources = [source("s", status="retracted"), source("s2", status="retracted")]
    world.edges = [
        edge("e9", "d", "supports", "b"),
        edge("e8", "d", "supports", "c"),
        edge("e1", "b", "supports", "a"),
        edge("e2", "c", "supports", "a"),
        edge("e3", "a", "supports", "s2"),
        edge("e4", "a", "supports", "s"),
    ]
    report = world.build()
    assert reopened(report)["d"] == ["e8", "e2", "e3"]
    why = claims_of(report)["d"]["reopened_by_retraction"]
    assert why["retracted_source_id"] == "s2"
    assert (why["affected_edge_ids"], why["unaffected_support_edge_ids"]) == (["e8", "e9"], [])
    # A shorter path wins, even through a larger edge ID.
    world.edges.append(edge("e99", "d", "depends_on", "s"))
    assert reopened(world.build())["d"] == ["e99"]


def test_cycle_ends(world: World) -> None:
    world.claims = [claim(i) for i in "abc"]
    world.sources = [source("s", status="retracted"), source("s2")]
    world.edges = [
        edge("e1", "a", "supports", "b"),
        edge("e2", "b", "supports", "c"),
        edge("e3", "c", "supports", "a"),
        edge("e4", "b", "supports", "s"),
    ]
    assert reopened(world.build()) == {"b": ["e4"], "a": ["e1", "e4"], "c": ["e3", "e1", "e4"]}
    world.edges[3] = edge("e4", "b", "supports", "s2")
    report = world.build()
    assert (outcome(report), reopened(report)) == (VALID, {})


def test_an_edge_between_claims_rests_on_the_source_it_quotes(world: World) -> None:
    world.claims = [claim("c"), claim("d")]
    world.sources.append(source("s2", status="retracted"))
    world.edges += [edge("e2", "d", "supports", "c", pin=quote("s2"))]
    report = world.build()
    assert reopened(report) == {"d": ["e2"]}
    assert claims_of(report)["d"]["reopened_by_retraction"]["retracted_source_id"] == "s2"


def all_paths(edges: list[Row], roots: set[str], owner: str, seen: frozenset[str]) -> list[Any]:
    """Every path without a repeated claim, by plain enumeration."""
    out: list[Any] = []
    for item in edges:
        if item["claim_id"] != owner or item["relation"] not in ("supports", "depends_on"):
            continue
        if item["evidence_id"] in roots:
            out.append((1, [item["edge_id"]]))
        elif item["evidence_kind"] == "claim" and item["evidence_id"] not in seen:
            below = all_paths(edges, roots, item["evidence_id"], seen | {item["evidence_id"]})
            out += [(n + 1, [item["edge_id"], *path]) for n, path in below]
    return out


def test_cascade_against_brute_force_on_random_graphs(world: World) -> None:
    rng = random.Random(45)
    names = "abcdef"
    relations = ("supports", "depends_on", "contradicts", "replicates")
    cyclic = affected = 0
    for _ in range(150):
        world.claims = [claim(i, status="inconclusive") for i in names]
        world.sources = [source("s", status="retracted"), source("s1"), source("s2")]
        pairs = [(a, b) for a, b in itertools.product(names, (*names, "s")) if a != b]
        picked = [(i, "supports", "s1") for i in names]
        picked += [(a, rng.choice(relations), b) for a, b in rng.sample(pairs, 9)]
        numbers = rng.sample(range(10, 99), len(picked))
        world.edges = [edge(f"e{n}", a, r, b) for n, (a, r, b) in zip(numbers, picked, strict=True)]
        report = world.build(signing_seed=None)
        assert codes(report) == {"SIGNING_KEY_NOT_SUPPLIED"}
        expected: dict[str, list[str]] = {}
        for name in names:
            if paths := all_paths(world.edges, {"s"}, name, frozenset(name)):
                expected[name] = min(paths)[1]
        assert reopened(report) == expected
        affected += len(expected)
        carrying = {
            (e["claim_id"], e["evidence_id"])
            for e in world.edges
            if e["relation"] in ("supports", "depends_on")
        }
        cyclic += any((b, a) in carrying for a, b in carrying)
        files = report.files()
        for table in (world.claims, world.edges, world.sources):
            rng.shuffle(table)
        assert world.build(signing_seed=None).files() == files
    assert cyclic > 10
    assert affected > 100


# --- Parent baseline ----------------------------------------------------------------------------


def test_lineage_and_changes(world: World) -> None:
    world.claims = [claim("a"), claim("b"), claim("c")]
    world.edges = [edge(f"e{i}", i, "supports", "s") for i in "abc"]
    first = world.build()
    pin = world.parent(first)

    world.claims = [claim("a", status="frontier"), claim("c", outcome="Other"), claim("d")]
    world.edges = [edge(f"e{i}", i, "supports", "s") for i in "acd"]
    second = world.build(parent=pin)
    assert outcome(second) == VALID
    document = second.document
    assert document["baseline_version"] == 2
    assert document["parent"] == {
        "state": "verified",
        "parent_baseline_sha256": hashlib.sha256(first.files()[cg.GRAPH_FILE]).hexdigest(),
        "signer_public_key_hex": KEY.public_key_hex,
    }
    changes = document["changes_since_parent"]
    assert changes["claims"] == {"added": ["d"], "removed": ["b"], "revised": ["c"]}
    assert changes["edges"] == {"added": ["ed"], "removed": ["eb"], "revised": []}
    assert changes["claim_status"] == [{"claim_id": "a", "from": "consensus", "to": "frontier"}]
    assert "- claims removed: `b`" in second.markdown
    assert "- status of `a`: consensus to frontier" in second.markdown
    assert world.build(parent=world.parent(second)).document["baseline_version"] == 3


def test_a_retraction_after_the_parent_is_listed_and_cannot_be_taken_back(world: World) -> None:
    first = world.parent(world.build())
    world.sources = [source("s", status="retracted")]
    second = world.build(parent=first)
    changes = second.document["changes_since_parent"]
    assert (second.verdict, changes["newly_reopened"]) == ("VALID", ["c"])
    assert changes["claim_status"] == [{"claim_id": "c", "from": "consensus", "to": "inconclusive"}]
    assert changes["sources"]["revised"] == ["s"]
    assert changes["claims"]["revised"] == []

    pin = world.parent(second)
    assert outcome(world.build(parent=pin)) == VALID
    world.sources = [source("s")]
    assert outcome(world.build(parent=pin)) == ("REFUSED", {"RETRACTION_REVERSED"})
    world.sources = [source("s2")]
    world.edges = [edge("e", "c", "supports", "s2")]
    assert outcome(world.build(parent=pin)) == ("REFUSED", {"RETRACTION_REVERSED"})
    world.sources.append(source("s", status="retracted"))
    third = world.build(parent=pin)
    assert third.document["changes_since_parent"]["no_longer_reopened"] == ["c"]


REVERSED = ("REFUSED", {"RETRACTION_REVERSED"})


def retracted_parent(world: World) -> cg.ParentPin:
    world.sources = [source("s", status="retracted")]
    return world.parent(world.build())


def test_a_retracted_work_stays_retracted_under_any_id(world: World) -> None:
    pin = retracted_parent(world)
    world.edges = [edge("e", "c", "supports", "s3")]
    # Another retracted work takes the ID, and the original comes back as `s3`.
    world.sources = [source("s2", source_id="s", status="retracted"), source("s", source_id="s3")]
    report = world.build(parent=pin)
    assert outcome(report) == REVERSED
    assert [f["ids"] for f in report.document["findings"]] == [["s"], ["s3"]]
    # Either half of the identity is enough.
    for field in ("canonical_locator", "content_sha256"):
        fresh = source("s3")
        fresh[field] = source("s")[field]
        world.sources = [source("s2", source_id="s", status="retracted"), fresh]
        report = world.build(parent=pin)
        assert outcome(report) == REVERSED
        assert [f["ids"] for f in report.document["findings"]] == [["s"], ["s3"]]
    # The ID alone may not move to another work either.
    world.sources = [source("s2", source_id="s", status="retracted"), source("s3")]
    assert outcome(world.build(parent=pin)) == REVERSED
    # Honest: the retraction stays listed and the claim now rests on another work.
    world.sources = [source("s", status="retracted"), source("s3")]
    report = world.build(parent=pin)
    assert outcome(report) == VALID
    assert claims_of(report)["c"]["status"] == "consensus"


def identities(report: cg.Report) -> list[tuple[object, ...]]:
    return [
        tuple(row[k] for k in cg.Identity.model_fields)
        for row in report.document["source_identities"]
    ]


def test_a_retraction_cannot_be_shaken_off_in_small_steps(world: World) -> None:
    pin = retracted_parent(world)
    first = source("s", status="retracted")
    other = source("s2", source_id="s", status="retracted")
    # Honest on their own: a new digest, then a new locator.
    world.sources = [first | {"content_sha256": other["content_sha256"]}]
    second = world.build(parent=pin)
    assert outcome(second) == VALID
    world.sources = [other]
    third = world.build(parent=world.parent(second))
    assert outcome(third) == VALID
    old, new = ("doi:10.1/s", "doi:10.1/s2"), (first["content_sha256"], other["content_sha256"])
    expected = sorted([(old[0], new[0]), (old[0], new[1]), (old[1], new[1])])
    assert identities(third) == [("s", *form, True, True) for form in expected]
    # Three records, but one work.
    assert "- Retired identity records: 3" in third.markdown
    pin = world.parent(third)
    world.edges = [edge("e", "c", "supports", "s3")]
    world.sources = [other, source("s", source_id="s3")]
    assert outcome(world.build(parent=pin)) == REVERSED
    # The record survives a generation in which nothing happens.
    world.sources = [other, source("s3")]
    fourth = world.build(parent=pin)
    assert outcome(fourth) == VALID
    world.sources = [other, source("s", source_id="s3")]
    assert outcome(world.build(parent=world.parent(fourth))) == REVERSED


@pytest.mark.parametrize("idle", [False, True])
@pytest.mark.parametrize("field", ["content_sha256", "canonical_locator"])
def test_a_retraction_reaches_the_forms_a_work_had_before(
    world: World, field: str, idle: bool
) -> None:
    """The form changes in the same step as the retraction, or one step earlier."""
    changed = {field: source("s2")[field]}
    first = world.build()
    if idle:  # Changed, but still active: nothing is retired yet.
        world.sources = [source("s", status="corrected", **changed)]
        for _ in range(2):
            first = world.build(parent=world.parent(first))
            assert outcome(first) == VALID
            assert reopened(first) == {}
    world.sources = [source("s", status="retracted", **changed)]
    second = world.build(parent=world.parent(first))
    assert outcome(second) == VALID
    assert reopened(second) == {"c": ["e"]}
    third = world.build(parent=world.parent(second))

    world.edges = [edge("e", "c", "supports", "s3")]
    kept = next(k for k in ("content_sha256", "canonical_locator") if k != field)
    for half in ([field], [field, kept]):  # What only the first form had, then all of it.
        returned = source("s3") | {k: source("s")[k] for k in half}
        world.sources = [source("s", status="retracted", **changed), returned]
        if kept in half:
            world.sources[0][kept] = source("s")[kept]
            world.sources[1][kept] = source("s3")[kept]
        report = world.build(parent=world.parent(third))
        assert outcome(report) == REVERSED
        assert report.document["findings"][0]["ids"] == ["s3"]
    # Honest: another work, while the retraction stays listed.
    world.sources[1] = source("s3")
    report = world.build(parent=world.parent(third))
    assert outcome(report) == VALID
    assert claims_of(report)["c"]["status"] == "consensus"


def test_records_are_retired_only_once_the_work_is_retracted(world: World) -> None:
    first = world.build()
    world.sources = [source("s", status="corrected", content_sha256=sha("v2"))]
    second = world.build(parent=world.parent(first))
    assert [row[-2:] for row in identities(second)] == [(False, False), (False, False)]
    assert "- Retired identity records: 0" in second.markdown
    world.sources = [source("s", status="retracted", content_sha256=sha("v2"))]
    third = world.build(parent=world.parent(second))
    assert sorted(row[-2:] for row in identities(third)) == [(False, True), (True, True)]
    assert "- Retired identity records: 2" in third.markdown


def test_a_removed_source_is_remembered(world: World) -> None:
    world.sources.append(source("s2"))
    first = world.build()
    world.sources.pop()
    second = world.build(parent=world.parent(first))
    assert outcome(second) == VALID
    # The removed work returns under another ID, retracted. Then its first form returns as active.
    world.sources.append(source("s2", source_id="s4", content_sha256=sha("v2"), status="retracted"))
    third = world.build(parent=world.parent(second))
    assert outcome(third) == VALID
    world.sources.append(source("s2", canonical_locator="mirror"))
    report = world.build(parent=world.parent(third))
    assert outcome(report) == REVERSED
    assert report.document["findings"][0]["ids"] == ["s2"]


def aliased(world: World) -> cg.ParentPin:
    """The parent lists `s`. Then `s` gets a new digest, and `s2` has the old one elsewhere."""
    pin = world.parent(world.build())
    old = source("s")
    world.sources = [
        source("s", content_sha256=sha("v2")),
        source("s2", content_sha256=old["content_sha256"]),
        source("s3"),
    ]
    return pin


@pytest.mark.parametrize("relation", ["contradicts", "fails_to_replicate"])
@pytest.mark.parametrize(("cited", "alias"), [("s", "s2"), ("s2", "s")])
def test_an_earlier_form_of_a_work_is_not_a_separate_resolution(
    world: World, cited: str, alias: str, relation: str
) -> None:
    blocked = ("REFUSED", {"UNRESOLVED_CONTRADICTION"})
    pin = aliased(world)
    first = pin.path.read_bytes()
    world.edges.append(edge("e2", "c", relation, cited))
    same = world.edges[1]["pin"] | {"source_id": alias, "locator": "page 7"}
    world.resolutions = [resolution("r", "e2", pin=same)]
    assert outcome(world.build(parent=pin)) == blocked
    # Honest: the same words in another work, or other words in this one.
    for other in ({"source_id": "s3"}, {"quote_sha256": sha("other words")}):
        world.put("parent.json", first)
        world.resolutions = [resolution("r", "e2", pin=same | other)]
        second = world.build(parent=pin)
        assert outcome(second) == VALID
        assert second.document["graph"]["edges"][1]["contradiction"] == "resolved"
        # The next generation knows the alias only from the records of its parent.
        world.resolutions = [resolution("r", "e2", pin=same)]
        assert outcome(world.build(parent=world.parent(second))) == blocked
    # Without the sources, those records still prove that both IDs name one work.
    pin = world.parent(second)
    world.save()[2].unlink()
    report = world.build(save=False, parent=pin)
    assert outcome(report) == ("REFUSED", {"INPUT_MISSING", "UNRESOLVED_CONTRADICTION"})


def test_a_signed_parent_cannot_resolve_with_an_alias(world: World) -> None:
    pin = aliased(world)
    world.edges.append(edge("e2", "c", "contradicts", "s"))
    same = world.edges[1]["pin"] | {"source_id": "s2"}
    world.resolutions = [resolution("r", "e2", pin=same | {"quote_sha256": sha("other words")})]
    second = world.build(parent=pin)
    assert outcome(with_parent(world, resigned(second, unchanged))) == VALID
    report = with_parent(world, resigned(second, in_row("resolutions", "pin", same)))
    assert outcome(report) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})


def test_a_missing_parent_leaves_a_possible_alias_open(world: World) -> None:
    pin = aliased(world)
    world.edges.append(edge("e2", "c", "contradicts", "s"))
    same = world.edges[1]["pin"] | {"source_id": "s2"}
    world.resolutions = [resolution("r", "e2", pin=same)]
    pin.path.unlink()
    for status in ("consensus", "refuted"):  # One needs the resolution, the other its absence.
        world.claims[0]["status"] = status
        report = world.build(parent=pin)
        assert outcome(report) == ("INCOMPLETE", {"INPUT_MISSING"})
        assert report.document["graph"]["edges"][1]["contradiction"] == "unresolved"


def test_a_missing_parent_does_not_hide_a_retracted_resolution(world: World) -> None:
    pin = aliased(world)
    world.edges.append(edge("e2", "c", "contradicts", "s"))
    same = world.edges[1]["pin"] | {"source_id": "s2"}
    world.resolutions = [resolution("r", "e2", pin=same)]
    world.sources[1].update(status="retracted", retraction_notice="notice")
    pin.path.unlink()
    # Whether or not `s2` is an alias, a retracted source resolves nothing.
    blocked = ("REFUSED", {"INPUT_MISSING", "UNRESOLVED_CONTRADICTION"})
    assert outcome(world.build(parent=pin)) == blocked
    # A separate citation still resolves, so only the parent is open.
    world.resolutions.append(resolution("r2", "e2", pin=quote("s3")))
    report = world.build(parent=pin)
    assert outcome(report) == ("INCOMPLETE", {"INPUT_MISSING"})
    assert report.document["graph"]["edges"][1]["contradiction"] == "resolved"


def test_a_retraction_still_reaches_every_alias(world: World) -> None:
    pin = aliased(world)
    world.edges = [edge("e", "c", "supports", "s2")]
    second = world.build(parent=pin)
    assert outcome(second) == VALID
    pin = world.parent(second)
    world.sources[0].update(status="retracted", retraction_notice="notice")
    report = world.build(parent=pin)
    assert outcome(report) == REVERSED
    assert report.document["findings"][0]["ids"] == ["s2"]
    world.sources[1].update(status="retracted", retraction_notice="notice")
    report = world.build(parent=pin)
    assert outcome(report) == VALID
    assert reopened(report) == {"c": ["e"]}
    assert claims_of(report)["c"]["status"] == "inconclusive"


def test_a_source_id_always_names_one_work(world: World) -> None:
    pin = world.parent(world.build())
    world.sources = [source("s2", source_id="s")]
    assert outcome(world.build(parent=pin)) == ("REFUSED", {"SOURCE_ID_REUSED"})
    for field in ("content_sha256", "canonical_locator"):
        world.sources = [source("s", **{field: source("s2")[field]})]
        assert outcome(world.build(parent=pin)) == VALID


def test_history_is_bounded_and_never_shortened(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cg, "MAX_IDENTITIES", 2)
    first = world.build()
    world.sources = [source("s", content_sha256=sha("v2"))]
    second = world.build(parent=world.parent(first))
    assert outcome(second) == VALID
    assert len(identities(second)) == 2
    pin = world.parent(second)
    assert outcome(world.build(parent=pin)) == VALID
    world.sources = [source("s", content_sha256=sha("v3"))]
    report = world.build(parent=pin)
    assert outcome(report) == ("REFUSED", {"HISTORY_LIMIT_REACHED"})
    assert report.document["source_identities"] is None
    # A parent over the limit is refused as well.
    monkeypatch.setattr(cg, "MAX_IDENTITIES", 1)
    assert outcome(world.build(parent=pin)) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})


def test_lineage_against_brute_force_on_random_histories(world: World) -> None:
    """The oracle groups the forms by comparing all pairs until nothing changes any more."""
    rng = random.Random(47)
    seen: set[str] = set()
    longest = 0
    world.edges = [edge("e", "c", "contradicts", "s0")]
    world.claims = [claim("c", status="inconclusive")]
    fixed = source("s0")
    for _ in range(40):
        listed: list[tuple[str, str, str, bool]] = []
        last: list[tuple[str, str, str, bool]] = []
        parent: cg.ParentPin | None = None
        for generation in range(6):
            names = rng.sample(("s1", "s2", "s3"), rng.randint(1, 3))
            locators, digests = rng.sample("ABCDE", 3), rng.sample("VWXYZ", 3)
            rows = [(n, locators[i], digests[i], rng.random() < 0.3) for i, n in enumerate(names)]
            if last and rng.random() < 0.8:  # Mostly small steps from the last generation.
                rows = [
                    (n, a, sha_name, gone or rng.random() < 0.2) for n, a, sha_name, gone in last
                ]
                n, a, b, gone = rows[0]
                rows[0] = rng.choice(
                    [(n, a, rng.choice("VWXYZ"), gone), (n, rng.choice("ABCDE"), b, gone)]
                )
                if len({x[1] for x in rows}) < len(rows) or len({x[2] for x in rows}) < len(rows):
                    continue
            world.sources = [fixed] + [
                source(
                    n,
                    canonical_locator=a,
                    content_sha256=sha(b),
                    status="retracted" if gone else "active",
                )
                for n, a, b, gone in rows
            ]
            forms = listed + rows
            group = list(range(len(forms)))
            for _ in forms:
                for i, j in itertools.product(range(len(forms)), repeat=2):
                    if forms[i][1] == forms[j][1] or forms[i][2] == forms[j][2]:
                        group[i] = group[j] = min(group[i], group[j])
            gone_works = {g for g, form in zip(group, forms, strict=True) if form[3]}
            now = dict(zip([row[0] for row in rows], range(len(listed), len(forms)), strict=True))
            back = {n for n, i in now.items() if not forms[i][3] and group[i] in gone_works}
            for i, form in enumerate(forms):
                i_now = now.get(form[0])
                if form[3] and (i_now is None or not forms[i_now][3] or group[i_now] != group[i]):
                    back.add(form[0])
            reused = {
                a[0]
                for (g, a), (h, b) in itertools.product(zip(group, forms, strict=True), repeat=2)
                if a[0] == b[0] and g != h
            } - back
            report = world.build(parent=parent)
            expected = {("RETRACTION_REVERSED", n) for n in back}
            expected |= {("SOURCE_ID_REUSED", n) for n in reused}
            assert {(f["code"], *f["ids"]) for f in report.document["findings"]} == expected
            seen |= {code for code, _ in expected}
            if expected:
                continue  # Not signed: the history goes on from the last good generation.
            parent, listed, last = world.parent(report), forms, rows
            longest = max(longest, generation)
            retired = {form[:3] for g, form in zip(group, forms, strict=True) if g in gone_works}
            got = {(i[0], i[1], i[2]) for i in identities(report) if i[-1]}
            assert got == {(n, a, sha(b)) for n, a, b in retired}
            assert len(identities(report)) == len({form[:3] for form in forms}) + 1
    assert seen == {"RETRACTION_REVERSED", "SOURCE_ID_REUSED"}
    assert longest == 5


def test_a_change_of_the_submitted_status_alone_is_listed(world: World) -> None:
    pin = retracted_parent(world)
    unchanged = world.build(parent=pin)
    assert unchanged.document["changes_since_parent"]["claim_declared_status"] == []
    world.claims[0]["status"] = "inconclusive"
    report = world.build(parent=pin)
    assert outcome(report) == VALID
    changes = report.document["changes_since_parent"]
    assert changes["claim_status"] == []
    assert changes["claim_declared_status"] == [
        {"claim_id": "c", "from": "consensus", "to": "inconclusive"}
    ]
    assert "- submitted status of `c`: consensus to inconclusive" in report.markdown


def resigned(report: cg.Report, change: Callable[[Row], object]) -> bytes:
    """A baseline that the trusted key signed after ``change``."""
    document = json.loads(canonical_json_bytes(report.document))
    del document["signature_hex"]
    change(document)
    signature = KEY.sign(cg.SIGNATURE_DOMAIN + canonical_json_bytes(document)).hex()
    return canonical_json_bytes(document | {"signature_hex": signature}) + b"\n"


def with_parent(world: World, data: bytes) -> cg.Report:
    pin = cg.ParentPin(
        world.put("parent.json", data), hashlib.sha256(data).hexdigest(), KEY.public_key
    )
    return world.build(parent=pin)


def in_row(table: str, field: str, value: object) -> Callable[[Row], object]:
    return lambda document: document["graph"][table][0].update({field: value})


BAD_PARENTS: list[Callable[[Row], object]] = [
    in_row("claims", "status", "CANARY"),
    in_row("claims", "declared_status", "CANARY"),
    in_row("claims", "declared_status", "frontier"),
    in_row("claims", "claim_id", "CANARY with spaces"),
    in_row("claims", "claim_id", 7),
    in_row("claims", "CANARY", 1),
    in_row("claims", "human_effect", "yes"),
    in_row("claims", "hypothesis", "\u200d"),
    in_row("claims", "reopened_by_retraction", None),
    in_row("claims", "effect", {"size": 1, "unit": "d", "interval": "not_reported", "n": 1}),
    in_row("edges", "relation", "CANARY"),
    in_row("edges", "contradiction", "resolved"),
    in_row("edges", "evidence_id", "absent"),
    in_row("resolutions", "reason", ""),
    in_row("sources", "status", "active"),
    in_row("sources", "status", "CANARY"),
    in_row("sources", "content_sha256", "CANARY"),
    lambda d: d["graph"]["claims"].append(d["graph"]["claims"][0]),
    lambda d: d["graph"]["claims"][0].pop("mechanism"),
    lambda d: d["graph"]["claims"][0].pop("status"),
    lambda d: d["graph"]["edges"].reverse(),
    lambda d: d["graph"].update(edges={}),
    lambda d: d["graph"].update(claims=["CANARY"]),
    lambda d: d["graph"].update(claims=None),
    lambda d: d["graph"].pop("sources"),
    lambda d: d["graph"].update(CANARY=1),
    lambda d: d["graph"]["counts"]["status"].update(consensus=9),
    lambda d: d.update(CANARY=1),
    lambda d: d.update(findings=[1]),
    lambda d: d.update(baseline_version=2),
    lambda d: d.pop("source_identities"),
    lambda d: d.update(source_identities=[]),
    lambda d: d.update(source_identities=d["source_identities"] * 2),
    lambda d: d["source_identities"].reverse(),
    lambda d: d["source_identities"][0].update(source_id="CANARY with spaces"),
    lambda d: d["source_identities"][0].update(canonical_locator=" doi:10.1/s"),
    lambda d: d["source_identities"][0].update(retired=False),
    lambda d: d["source_identities"][0].update(retracted=False),
    lambda d: d["source_identities"][1].update(retired=True),
]


@pytest.mark.parametrize("change", BAD_PARENTS)
def test_a_signed_parent_is_validated_before_use(
    world: World, change: Callable[[Row], object]
) -> None:
    world.sources = [source("s", status="retracted"), source("s2")]
    world.edges.append(edge("e2", "c", "contradicts", "s2"))
    world.resolutions = [resolution("r", "e2")]
    first = world.build()
    assert outcome(with_parent(world, resigned(first, lambda _: None))) == VALID
    report = with_parent(world, resigned(first, change))
    assert outcome(report) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})
    assert report.document["changes_since_parent"] is None
    assert "CANARY" not in str(report.files()).upper()


def unchanged(_: Row) -> None:
    pass


def no_claims(document: Row) -> None:
    document["graph"].update(claims=[], edges=[])


def mechanistic_consensus(document: Row) -> None:
    """Only the ceiling forbids this: the source has the tier and studied humans."""
    for table in ("claims", "sources"):
        document["graph"][table][0]["evidence_tier"] = "mechanistic"


def invented(source_id: str, **changes: Any) -> Callable[[Row], object]:
    """Add one identity record that no source in the file explains."""

    def change(document: Row) -> None:
        row = {
            "source_id": source_id,
            "canonical_locator": "zother",
            "content_sha256": sha("other"),
            "retracted": False,
            "retired": False,
        } | changes
        rows = [*document["source_identities"], row]
        keys = ("source_id", "canonical_locator", "content_sha256")
        document["source_identities"] = sorted(rows, key=lambda r: [r[k] for k in keys])

    return change


GONE = {"retracted": True, "retired": True}
LINKED = {"canonical_locator": "doi:10.1/s", "retired": True}


@pytest.mark.parametrize(
    "change", [invented("s", **GONE), invented("s"), invented("s9"), invented("s", **LINKED)]
)
def test_a_first_baseline_has_no_earlier_history(
    world: World, change: Callable[[Row], object]
) -> None:
    world.sources = [source("s", status="retracted")]
    first = world.build()
    world.sources.append(source("s8", canonical_locator="zother"))
    assert outcome(with_parent(world, resigned(first, lambda _: None))) == VALID
    report = with_parent(world, resigned(first, change))
    assert outcome(report) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})


@pytest.mark.parametrize(
    ("change", "good"),
    [
        (unchanged, True),
        # Not connected to the work that this ID names.
        (invented("s"), False),
        (invented("s", **GONE), False),
        # Retracted, but not listed as such by any source.
        (invented("s9", **GONE), False),
        # Fits, but holds a credential.
        (
            invented(
                "s",
                canonical_locator="pass" + "word=CanaryValue12345",
                content_sha256=sha("content s"),
                retired=True,
            ),
            False,
        ),
        # Possible history, so it rests on trust in the signer: an earlier form, a removed source.
        (invented("s", **LINKED), True),
        (invented("s9"), True),
    ],
)
def test_later_history_must_fit_the_sources(
    world: World, change: Callable[[Row], object], good: bool
) -> None:
    world.sources = [source("s", status="retracted")]
    second = world.build(parent=world.parent(world.build()))
    report = with_parent(world, resigned(second, change))
    assert outcome(report) == (VALID if good else ("REFUSED", {"PARENT_NOT_A_BASELINE"}))
    assert "rest on trust in its signer" in " ".join(report.document["notes"])


def rederived(report: cg.Report, change: Callable[[Row], object]) -> bytes:
    """Like ``resigned``, with all counts and flags made to fit the changed rows."""

    def both(document: Row) -> None:
        change(document)
        for row in document["graph"]["claims"]:
            row["status"] = row["declared_status"]
        counts = {name: 0 for name in STATUSES}
        for row in document["graph"]["claims"]:
            counts[row["status"]] += 1
        document["graph"]["counts"].update(status=counts, declared_status=counts)

    return resigned(report, both)


@pytest.mark.parametrize(
    "change",
    [
        in_row("sources", "human_subjects", False),
        in_row("sources", "evidence_tier", "observational"),
        in_row("claims", "evidence_tier", "animal"),
        in_row("claims", "declared_status", "failed_replication"),
        in_row("claims", "certainty", "low"),
        in_row("edges", "relation", "depends_on"),
        no_claims,
        mechanistic_consensus,
    ],
)
def test_a_signed_parent_must_keep_the_rules(world: World, change: Callable[[Row], object]) -> None:
    world.edges.append(edge("e2", "c", "contradicts", "s", certainty="low"))
    first = world.build()
    assert outcome(with_parent(world, rederived(first, lambda _: None))) == VALID
    # Only a harmless change: the parent still keeps every rule.
    harmless = rederived(first, in_row("claims", "declared_status", "frontier"))
    assert outcome(with_parent(world, harmless)) == VALID
    report = with_parent(world, rederived(first, change))
    assert outcome(report) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})


@pytest.mark.parametrize("table", ["claims", "edges", "resolutions", "sources"])
def test_a_signed_parent_must_keep_the_row_limits(
    world: World, table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.claims.append(claim("d"))
    world.sources.append(source("s2"))
    world.edges += [edge("e2", "d", "supports", "s"), edge("e3", "c", "contradicts", "s2")]
    world.resolutions = [resolution("r", "e3"), resolution("r2", "e3")]
    pin = world.parent(world.build())
    count = {"claims": 2, "edges": 3, "resolutions": 2, "sources": 2}[table]
    world.claims, world.sources = [claim("c")], [source("s")]
    world.edges, world.resolutions = [edge("e", "c", "supports", "s")], []
    monkeypatch.setitem(cg.MAX_ROWS, table, count)
    assert outcome(world.build(parent=pin)) == VALID
    monkeypatch.setitem(cg.MAX_ROWS, table, count - 1)
    assert outcome(world.build(parent=pin)) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})


@pytest.mark.parametrize(
    "size", ["-1.50E+3", "0", "-0.0", "0e-30", "1e5", "1234e-9", "9" * 40, "2" * 38 + "e5"]
)
def test_a_parent_with_exact_numbers_is_accepted(world: World, size: str) -> None:
    world.save()
    text = (world.folder / "claims.json").read_text()
    text = text.replace('"size": "not_reported"', f'"size": {size}')
    text = text.replace(
        '"interval": "not_reported"', '"interval": {"lower": -2, "upper": 0.10, "level": 0.95}'
    )
    world.put("claims.json", text.encode())
    first = world.build(save=False)
    second = world.build(save=False, parent=world.parent(first))
    assert outcome(second) == VALID
    assert second.document["changes_since_parent"]["claims"]["revised"] == []


@pytest.mark.parametrize("depth", [cg.MAX_DEPTH, cg.MAX_DEPTH + 1, 500, 1100, 5000])
def test_depth_is_bounded_in_every_input(world: World, depth: int) -> None:
    nested = b"[" * (depth - 1) + b"]" * (depth - 1)
    too_deep = depth > cg.MAX_DEPTH
    first = world.build().files()[cg.GRAPH_FILE]
    report = with_parent(world, first.replace(b"{", b'{"more":' + nested + b",", 1))
    # At the limit the parent is parsed, and its signature does not fit.
    code = "PARENT_NESTED_TOO_DEEPLY" if too_deep else "PARENT_INVALID_SIGNATURE"
    assert outcome(report) == ("REFUSED", {code})
    for name in ("claims", "evidence", "sources"):
        world.save()
        world.put(f"{name}.json", b'{"more":' + nested + b"}")
        codes_found = codes(world.build(save=False)) - {"DANGLING_REFERENCE"}
        assert codes_found == {"NESTED_TOO_DEEPLY" if too_deep else "INVALID_ENVELOPE"}


def test_a_source_that_only_changes_status_is_listed(world: World) -> None:
    pin = world.parent(world.build())
    world.sources[0]["status"] = "corrected"
    changes = world.build(parent=pin).document["changes_since_parent"]
    assert changes["sources"] == {"added": [], "removed": [], "revised": ["s"]}


def test_parent_is_checked_before_use(world: World) -> None:
    report = world.build()
    raw = report.files()[cg.GRAPH_FILE]

    def attempt(
        data: bytes,
        sha256: str | None = None,
        public_key: bytes = KEY.public_key,
        path: Path | None = None,
    ) -> tuple[str, set[str]]:
        path = path or world.put("bad.json", data)
        sha256 = sha256 or hashlib.sha256(data).hexdigest()
        result = world.build(parent=cg.ParentPin(path, sha256, public_key))
        assert result.document["parent"]["state"] == "not usable"
        assert result.document["changes_since_parent"] is None
        assert result.document["baseline_version"] is None
        return outcome(result)

    def signed(**changes: Any) -> bytes:
        document = {k: v for k, v in (report.document | changes).items() if k != "signature_hex"}
        signature = KEY.sign(cg.SIGNATURE_DOMAIN + canonical_json_bytes(document)).hex()
        return canonical_json_bytes(document | {"signature_hex": signature}) + b"\n"

    assert signed() == raw
    assert attempt(raw, sha256="0" * 64) == ("REFUSED", {"PARENT_DIGEST_MISMATCH"})
    assert attempt(raw, public_key=OTHER.public_key) == ("REFUSED", {"PARENT_WRONG_KEY"})
    tampered = raw.replace(b'"status":"consensus"', b'"status":"withdrawn"')
    assert attempt(tampered) == ("REFUSED", {"PARENT_INVALID_SIGNATURE"})
    assert attempt(signed(verdict="REFUSED")) == ("REFUSED", {"PARENT_NOT_VALID"})
    assert attempt(signed(graph=None)) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})
    assert attempt(signed(baseline_version=0)) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})
    assert attempt(b"[]") == ("REFUSED", {"PARENT_NOT_A_BASELINE"})
    assert attempt(b'{"a":1,"a":1}') == ("REFUSED", {"PARENT_DUPLICATE_KEY"})
    unsigned = world.build(signing_seed=None).files()[cg.GRAPH_FILE]
    assert attempt(unsigned) == ("REFUSED", {"PARENT_NOT_A_BASELINE"})
    assert attempt(raw, path=world.folder / "absent") == ("INCOMPLETE", {"INPUT_MISSING"})


# --- Untrusted input ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b'{"schema": 1, "schema": 1}', "DUPLICATE_KEY"),
        (b'{"claims": [{"x": {"SECRET-key": 1, "SECRET-key": 1}}]}', "DUPLICATE_KEY"),
        (b"[NaN]", "NUMBER_OUT_OF_RANGE"),
        (b"[Infinity]", "NUMBER_OUT_OF_RANGE"),
        (b"[-Infinity]", "NUMBER_OUT_OF_RANGE"),
        (b"[1e999]", "NUMBER_OUT_OF_RANGE"),
        (b"[-1e999]", "NUMBER_OUT_OF_RANGE"),
        (b"[1e-999]", "NUMBER_OUT_OF_RANGE"),
        (b"[1e99999999999999999999]", "NUMBER_OUT_OF_RANGE"),
        (b"[" + b"1" * 41 + b"]", "NUMBER_OUT_OF_RANGE"),
        (b"[" * 200_000, "NESTED_TOO_DEEPLY"),
        (b"\xff", "INVALID_JSON"),
        (b"", "INVALID_JSON"),
        (b"[]", "INVALID_ENVELOPE"),
        (b'{"schema": "swarmlab.claim-graph.claims.v2", "claims": []}', "INVALID_ENVELOPE"),
        (b'{"schema": "swarmlab.claim-graph.claims.v1"}', "INVALID_ENVELOPE"),
        (b'{"schema": "swarmlab.claim-graph.claims.v1", "claims": {}}', "INVALID_ENVELOPE"),
        (b'{"schema": "swarmlab.claim-graph.claims.v1", "claims": []}', "EMPTY_GRAPH"),
    ],
)
def test_strict_json(world: World, raw: bytes, code: str) -> None:
    world.save()
    world.put("claims.json", raw)
    report = world.build(save=False)
    # Without its claim, the edge of the honest graph dangles.
    assert (report.verdict, codes(report) - {"DANGLING_REFERENCE"}) == ("REFUSED", {code})
    assert "SECRET" not in str(report.files())


@pytest.mark.parametrize("name", ["evidence", "sources"])
def test_every_input_is_parsed_strictly(world: World, name: str) -> None:
    world.save()
    world.put(f"{name}.json", b'{"schema": 1e999}')
    assert outcome(world.build(save=False)) == ("REFUSED", {"NUMBER_OUT_OF_RANGE"})


def test_numbers_stay_exact(world: World) -> None:
    world.save()
    text = (world.folder / "claims.json").read_text()
    exact = text.replace('"size": "not_reported"', '"size": 1.500000000000000001')
    exact = exact.replace(
        '"interval": "not_reported"',
        '"interval": {"lower": -2, "upper": 9007199254740993, "level": 0.95}',
    )
    world.put("claims.json", exact.encode())
    report = world.build(save=False)
    assert outcome(report) == VALID
    assert claims_of(report)["c"]["effect"] == {
        "size": "1.500000000000000001",
        "unit": "d",
        "interval": {"lower": "-2", "upper": "9007199254740993", "level": "0.95"},
        "n": 40,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("size", None),
        ("size", "1.5"),
        ("size", True),
        ("size", "unknown"),
        ("n", 0),
        ("n", 1.5),
        ("n", True),
        ("n", None),
        ("interval", None),
        ("interval", {"lower": 2, "upper": 1, "level": 0.95}),
        ("interval", {"lower": 1, "upper": 2, "level": 1}),
        ("interval", {"lower": 1, "upper": 2, "level": 0}),
        ("interval", {"lower": 1, "upper": "2", "level": 0.95}),
        ("unit", ""),
    ],
)
def test_effects_are_numbers_or_not_reported(world: World, field: str, value: Any) -> None:
    world.claims[0]["effect"][field] = value
    assert outcome(world.build()) == ("REFUSED", {"INVALID_FIELD"})


@pytest.mark.parametrize(
    "change",
    [
        {"claim_id": "a b"},
        {"claim_id": "x" * 65},
        {"hypothesis": "two\nlines"},
        {"hypothesis": "\u202ereversed"},
        {"hypothesis": "\ud800"},
        {"hypothesis": "x" * 2001},
        {"hypothesis": "  "},
        {"confounders": [{"name": "age", "handled": None}]},
        {"confounders": [{"name": "age", "handled": "yes"}]},
        {"confounders": [{"name": "age", "handled": h} for h in (True, False)]},
        {"certainty_reasons": []},
        {"certainty": "certain"},
        {"evidence_tier": "primary_code"},
        {"status": "supported"},
    ],
)
def test_invalid_claim_fields(world: World, change: Row) -> None:
    world.claims[0] |= change
    assert outcome(world.build()) == ("REFUSED", {"INVALID_FIELD"})


# Each kind of character that shows nothing but is not a control or format character, with both ends
# of the ranges.
BLANKS = "\u034f\u115f\u1160\u17b4\u17b5\u180b\u180d\u180f\u2800\u3164\ufe00\ufe0f\uffa0\U0001d159\U000e0100\U000e01ef"
VIETNAMESE = "Ng\u1ee7 \u0111\u1ee7 gi\u1ea5c gi\u1ea3m \u0111au"  # Enough sleep reduces pain.

# Hypothesis and whether it has a visible character.
SAMPLES: list[tuple[str, bool]] = [
    ("\u200d", False),
    ("\u200c", False),
    ("\u200d\u200c\u200d\u200d", False),
    (" \u200d ", False),
    ("\u00a0\u200c\u1680\u2003\u200d\u202f\u205f\u3000", False),
    *((blank, False) for blank in BLANKS),
    *((f" {blank}\u3000{blank}", False) for blank in BLANKS),
    *((f"\u200d{blank}\u200c", False) for blank in BLANKS),
    (BLANKS, False),
    (" \U0001d159\u200d", False),
    ("\U0001d159字", True),
    ("\u0301", False),  # Combining marks alone: accent, Hindi vowel sign, enclosing keycap.
    ("\u093e", False),
    (" \u20e3\u200d", False),
    ("a", True),
    ("7", True),
    ("?", True),
    ("+", True),
    ("\u200d\u3164 a", True),
    ("Vitamin D lowers the risk of falls.", True),
    # Persian, "I want to sleep", with a non-joiner inside the verb.
    ("\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645 \u0628\u062e\u0648\u0627\u0628\u0645", True),
    # Hindi, "test of the eye", with a joiner inside a conjunct.
    ("\u091a\u0915\u094d\u200d\u0937\u0941 \u092a\u0930\u0940\u0915\u094d\u200d\u0937\u093e", True),
    (
        "A family \U0001f468\u200d\U0001f469\u200d\U0001f467 with a \u2764\ufe0f sleeps longer.",
        True,
    ),
    # Arabic, "sleep reduces pain".
    (
        "\u0627\u0644\u0646\u0648\u0645 \u064a\u0642\u0644\u0644 \u0627\u0644\u0623\u0644\u0645",
        True,
    ),
    # Korean, "sleep reduces pain", in syllables and in single letters.
    ("\uc218\uba74\uc740 \ud1b5\uc99d\uc744 \uc904\uc778\ub2e4", True),
    (
        unicodedata.normalize("NFD", "\uc218\uba74\uc740 \ud1b5\uc99d\uc744 \uc904\uc778\ub2e4"),
        True,
    ),
    # Japanese, "sleep reduces pain".
    ("\u7761\u7720\u306f\u75db\u307f\u3092\u8efd\u6e1b\u3059\u308b\u3002", True),
    (unicodedata.normalize("NFC", VIETNAMESE), True),
    (unicodedata.normalize("NFD", VIETNAMESE), True),
]


@pytest.mark.parametrize(("text", "visible"), SAMPLES, ids=[ascii(text) for text, _ in SAMPLES])
def test_a_hypothesis_needs_a_visible_character(world: World, text: str, visible: bool) -> None:
    world.claims[0]["hypothesis"] = text
    report = world.build()
    if visible:
        assert outcome(report) == VALID
        published = json.loads(report.files()[cg.GRAPH_FILE])
        assert published["graph"]["claims"][0]["hypothesis"] == text
    else:
        assert outcome(report) == ("REFUSED", {"INVALID_FIELD"})
        assert [f["field"] for f in report.document["findings"]] == ["hypothesis"]
        assert report.document["signature_hex"] is None


# --- Visible text in every free-text field -------------------------------------------------------

# Every free-text field of the models, and where `full` has a value for it.
TEXT_FIELDS: dict[str, tuple[str, int, *tuple[str | int, ...]]] = {
    "claims.hypothesis": ("claims", 0, "hypothesis"),
    "claims.mechanism": ("claims", 0, "mechanism"),
    "claims.population_context": ("claims", 0, "population_context"),
    "claims.intervention": ("claims", 0, "intervention"),
    "claims.comparator": ("claims", 0, "comparator"),
    "claims.outcome": ("claims", 0, "outcome"),
    "claims.time_horizon": ("claims", 0, "time_horizon"),
    "claims.effect.unit": ("claims", 0, "effect", "unit"),
    "claims.confounders.name": ("claims", 0, "confounders", 0, "name"),
    "claims.certainty_reasons": ("claims", 0, "certainty_reasons", 0),
    "edges.pin.locator": ("edges", 0, "pin", "locator"),
    "resolutions.reason": ("resolutions", 0, "reason"),
    "resolutions.pin.locator": ("resolutions", 0, "pin", "locator"),
    "sources.canonical_locator": ("sources", 0, "canonical_locator"),
    "sources.retraction_notice": ("sources", 3, "retraction_notice"),
}
UNSEEN = {
    "joiner": "\u200d",
    "Hangul filler": "\u3164",
    "Braille blank": "\u2800",
    "null notehead": "\U0001d159",
    "combining mark": "\u0301",
    "mixture": " \u200d\u3164\u0301\u2800\u200c\U0001d159",
}
PERSIAN = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"  # "I want", with a non-joiner.
FAMILY = "\U0001f468\u200d\U0001f469\u200d\U0001f467"  # One emoji out of three, with joiners.
SEEN = {
    "Persian": PERSIAN,
    "emoji": FAMILY,
    "Persian and emoji": f"{PERSIAN} {FAMILY}",
    "Japanese": "\u75db\u307f",
    "Hindi": "\u092a\u0930\u0940\u0915\u094d\u200d\u0937\u093e",
    "less": "<",
    "equal": "=",
    "percent": "%",
    "minus": "-",
    "accent on a letter": "e\u0301",
    "one letter among blanks": "\u200d\u3164a\u2800",
}
NOT_VISIBLE = ("REFUSED", {"INVALID_FIELD"})
BAD_PARENT = ("REFUSED", {"PARENT_NOT_A_BASELINE"})


def full(world: World) -> World:
    """A consensus with one resolved contradiction. Every free-text field has a value."""
    world.claims = [claim("c")]
    world.edges = [edge("e", "c", "supports", "s"), edge("x", "c", "contradicts", "s1")]
    world.resolutions = [resolution("r", "x", pin=quote("s2"))]
    world.sources = [*map(source, ("s", "s1", "s2")), source("s3", status="retracted")]
    return world


def put_text(world: World, field: str, text: str) -> None:
    *path, last = TEXT_FIELDS[field]
    place: Any = vars(world)
    for step in path:
        place = place[step]
    place[last] = text


def without_the_rule() -> Any:
    """The module as it was before any field needed a visible character. It signs older baselines."""
    path = Path(cg.__file__)
    code, rule = path.read_text(), "def _visible(text: str) -> str:\n"
    assert code.count(rule) == 1
    module = ModuleType("claim_graph_without_the_rule")
    sys.modules[module.__name__] = module  # Pydantic looks up the annotations there.
    exec(
        compile(code.replace(rule, rule + "    return text\n"), str(path), "exec"), module.__dict__
    )
    return module


OLD = without_the_rule()


def cli(world: World, output: Path, parent: cg.ParentPin | None = None) -> tuple[int, str, Row]:
    """The real command, from another directory."""
    claims, evidence, sources = world.save()
    pins: tuple[object, ...] = ()
    if parent is not None:
        pins = ("--parent", parent.path, "--parent-sha256", parent.sha256)
        pins += ("--parent-pubkey-hex", parent.public_key.hex())
    done = run(
        *("--claims", claims, "--evidence", evidence, "--sources", sources),
        *("--sources-sha256", hashlib.sha256(sources.read_bytes()).hexdigest()),
        *("--signing-seed-file", world.seed, "--output", output, *pins),
    )
    assert done.stderr == ""
    return done.returncode, done.stdout, json.loads((output / cg.GRAPH_FILE).read_bytes())


def text_fields(kind: Any, path: str, whole: Any = None) -> Iterator[tuple[str, Any]]:
    """Find every place for text in a type, with its full type. Only IDs and digests are left out."""
    whole = kind if whole is None else whole
    if kind in (cg.Id, cg.Sha256, int, bool, Decimal, NoneType) or get_origin(kind) is Literal:
        return
    if kind is str:
        yield path, whole
    elif isinstance(kind, TypeAliasType):
        yield from text_fields(kind.__value__, path, whole)
    elif get_origin(kind) is Annotated:
        yield from text_fields(get_args(kind)[0], path, whole)
    elif isinstance(kind, type) and issubclass(kind, BaseModel):
        hints = get_type_hints(kind, include_extras=True)
        for name in kind.model_fields:
            yield from text_fields(hints[name], f"{path}.{name}")
    else:
        assert get_args(kind), f"{path}: a type that this test does not know"
        for part in get_args(kind):
            yield from text_fields(part, path)


def shows_nothing_is_accepted(kind: Any) -> bool:
    try:
        TypeAdapter(kind).validate_python("\u200d")
    except ValidationError:
        return False
    return True


def test_no_free_text_field_is_without_the_rule() -> None:
    models = {
        "claims": cg.Claim,
        "edges": cg.Edge,
        "resolutions": cg.Resolution,
        "sources": cg.Source,
        "source_identities": cg.Identity,
    }
    fields = [found for name, model in models.items() for found in text_fields(model, name)]
    assert [path for path, kind in fields if shows_nothing_is_accepted(kind)] == []
    # The last one is derived. A new field also needs a place in `TEXT_FIELDS`.
    assert [path for path, _ in fields] == [*TEXT_FIELDS, "source_identities.canonical_locator"]


def test_the_search_for_free_text_finds_a_field_without_the_rule() -> None:
    class Inner(BaseModel):
        note: str | None

    class Outer(BaseModel):
        ident: cg.Id
        good: cg.Text
        plain: str
        many: list[Annotated[str, "any"]]
        inner: list[Inner]

    fields = dict(text_fields(Outer, "new"))
    assert list(fields) == ["new.good", "new.plain", "new.many", "new.inner.note"]
    accepted = [path for path, kind in fields.items() if shows_nothing_is_accepted(kind)]
    assert accepted == ["new.plain", "new.many", "new.inner.note"]


@pytest.mark.parametrize("text", UNSEEN.values(), ids=UNSEEN)
@pytest.mark.parametrize("field", TEXT_FIELDS)
def test_text_that_shows_nothing_is_refused(world: World, field: str, text: str) -> None:
    assert outcome(full(world).build()) == VALID
    put_text(world, field, text)
    assert outcome(world.build(tool=OLD)) == VALID  # Nothing else is wrong with it.
    report = world.build()
    assert outcome(report) == NOT_VISIBLE
    table, row, name, *_ = TEXT_FIELDS[field]
    found = [(f["where"], f["row"], f["field"]) for f in report.document["findings"]]
    assert found == [(table, row, name)]
    assert (report.document["graph"], report.document["signature_hex"]) == (None, None)


@pytest.mark.parametrize("field", TEXT_FIELDS)
def test_cli_refuses_text_that_shows_nothing(world: World, tmp_path: Path, field: str) -> None:
    """One call per field. The table gets one more row for each text."""
    table, index, name, *_ = TEXT_FIELDS[field]
    rows: list[Row] = vars(full(world))[table]
    honest, count = deepcopy(rows[index]), len(rows)
    for number, text in enumerate(UNSEEN.values()):
        put_text(world, field, text)
        rows.append(rows[index] | {next(iter(honest)): f"new{number}"})
        rows[index] = deepcopy(honest)
    code, stdout, document = cli(world, tmp_path / "new")
    assert (code, stdout) == (1, "REFUSED\nINVALID_FIELD\n")
    found = [(f["where"], f["row"], f["field"]) for f in document["findings"]]
    assert found == [(table, count + number, name) for number in range(len(UNSEEN))]
    assert (document["graph"], document["signature_hex"]) == (None, None)


@pytest.mark.parametrize("text", SEEN.values(), ids=SEEN)
def test_visible_text_is_accepted_unchanged(world: World, tmp_path: Path, text: str) -> None:
    for field in TEXT_FIELDS:
        put_text(full(world), field, text)
        report = world.build()
        assert outcome(report) == VALID
        assert report.files() == world.build(tool=OLD).files()
    for field in TEXT_FIELDS:
        put_text(world, field, text)
    code, _, document = cli(world, tmp_path / "new")
    assert code == 0
    for path in TEXT_FIELDS.values():
        value: Any = document["graph"]
        for step in path:
            value = value[step]
        assert value == text
    report = world.build()
    assert_pair(tmp_path / "new", report)
    assert report.files() == world.build(tool=OLD).files()
    # It also serves as a parent.
    second = world.build(parent=world.parent(report))
    assert outcome(second) == VALID
    assert second.files() == world.build(parent=world.parent(report), tool=OLD).files()


def test_absent_text_stays_absent(world: World) -> None:
    world.claims[0]["confounders"] = []
    world.claims[0]["effect"]["unit"] = "not_reported"
    world.edges[0]["pin"] = recomputed("r")
    report = world.build()
    assert outcome(report) == VALID
    assert report.document["graph"]["sources"][0]["retraction_notice"] is None
    assert report.files() == world.build(tool=OLD).files()


def test_a_contradiction_needs_a_readable_reason(world: World, tmp_path: Path) -> None:
    full(world).resolutions = []
    code, stdout, _ = cli(world, tmp_path / "open")
    assert (code, stdout) == (1, "REFUSED\nUNRESOLVED_CONTRADICTION\n")

    full(world).resolutions[0]["reason"] = "\u200d"
    code, stdout, document = cli(world, tmp_path / "unseen")
    assert (code, stdout) == (1, "REFUSED\nINVALID_FIELD\n")
    assert (document["graph"], document["signature_hex"]) == (None, None)

    code, _, document = cli(full(world), tmp_path / "readable")
    assert (code, document["graph"]["claims"][0]["status"]) == (0, "consensus")
    assert document["graph"]["edges"][1]["contradiction"] == "resolved"


@pytest.mark.parametrize("field", TEXT_FIELDS)
def test_an_older_baseline_with_unseen_text_is_no_parent(world: World, field: str) -> None:
    for text in UNSEEN.values():
        put_text(full(world), field, text)
        older = world.build(tool=OLD)
        assert outcome(older) == VALID
        pin, raw = world.parent(older), older.files()[cg.GRAPH_FILE]
        # The new inputs are readable, and only the rule for text stands against the parent.
        assert outcome(full(world).build(parent=pin, tool=OLD)) == VALID
        report = world.build(parent=pin)
        assert outcome(report) == BAD_PARENT
        assert report.document["signature_hex"] is None
        # The file is as it was, and its signature is genuine.
        assert pin.path.read_bytes() == raw
        assert cg.verify_baseline(raw, KEY.public_key) == older.document
    assert outcome(world.build()) == VALID  # The way on: a new first baseline.


def test_an_unseen_locator_that_only_the_history_has(world: World, tmp_path: Path) -> None:
    pin = None
    for text in UNSEEN.values():
        put_text(full(world), "sources.canonical_locator", text)
        first = world.parent(world.build(tool=OLD))
        second = full(world).build(parent=first, tool=OLD)
        assert outcome(second) == VALID
        shown = " ".join(text.split())
        assert shown not in [s["canonical_locator"] for s in second.document["graph"]["sources"]]
        assert shown in [i["canonical_locator"] for i in second.document["source_identities"]]
        pin = world.parent(second)
        assert outcome(world.build(parent=pin, tool=OLD)) == VALID
        assert outcome(world.build(parent=pin)) == BAD_PARENT
        assert cg.verify_baseline(pin.path.read_bytes(), KEY.public_key) == second.document
    code, stdout, _ = cli(world, tmp_path / "new", pin)
    assert (code, stdout) == (1, "REFUSED\nPARENT_NOT_A_BASELINE\n")


def test_an_older_baseline_with_visible_text_is_a_parent(world: World, tmp_path: Path) -> None:
    put_text(full(world), "sources.canonical_locator", PERSIAN)
    first = world.parent(world.build(tool=OLD))
    second = full(world).build(parent=first, tool=OLD)
    assert PERSIAN in [i["canonical_locator"] for i in second.document["source_identities"]]
    code, _, document = cli(world, tmp_path / "new", world.parent(second))
    assert (code, document["baseline_version"], document["parent"]["state"]) == (0, 3, "verified")


@pytest.mark.parametrize(
    "change",
    [
        {"status": "retracted", "retraction_notice": None},
        {"retraction_notice": "notice without a retraction"},
        {"evidence_tier": "animal"},
        {"content_sha256": "A" * 64},
    ],
)
def test_invalid_source_fields(world: World, change: Row) -> None:
    world.sources[0] |= change
    assert outcome(world.build()) == ("REFUSED", {"INVALID_FIELD"})


def test_limits(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    for table, limit in (("claims", 1), ("edges", 1), ("resolutions", 0), ("sources", 1)):
        monkeypatch.setitem(cg.MAX_ROWS, table, limit)
    assert outcome(world.build()) == VALID
    world.sources.append(source("s2"))
    assert outcome(world.build()) == ("REFUSED", {"TOO_MANY_ROWS"})
    world.sources.pop()
    size = max(path.stat().st_size for path in world.save())
    monkeypatch.setattr(cg, "MAX_INPUT_BYTES", size)
    assert outcome(world.build()) == VALID
    monkeypatch.setattr(cg, "MAX_INPUT_BYTES", size - 1)
    assert outcome(world.build()) == ("REFUSED", {"FILE_TOO_LARGE"})
    monkeypatch.setattr(cg, "MAX_INPUT_BYTES", size)
    monkeypatch.setattr(cg, "MAX_GRAPH_BYTES", 100)
    assert outcome(world.build()) == ("REFUSED", {"GRAPH_TOO_LARGE"})


def test_unknown_fields_and_credentials_are_not_echoed(world: World) -> None:
    world.claims[0]["CANARY"] = 1
    report = world.build()
    assert outcome(report) == ("REFUSED", {"UNKNOWN_FIELD"})
    assert "CANARY" not in str(report.files())
    del world.claims[0]["CANARY"]
    world.claims[0]["hypothesis"] = "pass" + "word=CanaryValue12345"
    report = world.build()
    assert outcome(report) == ("REFUSED", {"CREDENTIAL_DETECTED"})
    assert "Canary" not in str(report.files())


def _symlink(path: Path) -> None:
    path.rename(path.with_suffix(".real"))
    path.symlink_to(path.with_suffix(".real"))


def _fifo(path: Path) -> None:
    path.unlink()
    os.mkfifo(path)


def _folder(path: Path) -> None:
    path.unlink()
    path.mkdir()


@pytest.mark.parametrize("swap", [_symlink, _fifo, _folder])
def test_only_regular_files_are_read(world: World, swap: Callable[[Path], None]) -> None:
    world.save()
    swap(world.folder / "claims.json")
    assert outcome(world.build(save=False)) == ("REFUSED", {"UNSAFE_FILE"})


def test_links_and_dots_in_the_path_are_refused(world: World, tmp_path: Path) -> None:
    claims, evidence, sources = world.save()
    pin = hashlib.sha256(sources.read_bytes()).hexdigest()
    (tmp_path / "link").symlink_to(world.folder)
    for path in (tmp_path / "link/claims.json", world.folder / "../in/claims.json"):
        report = cg.build(path, evidence, sources, sources_sha256=pin, signing_seed=world.seed)
        assert outcome(report) == ("REFUSED", {"UNSAFE_FILE"})
    assert claims.is_file()


def test_markdown_shows_input_text_only_as_bounded_code(world: World) -> None:
    hostile = "` **IGNORE** [x](http://example.org) <b> | \u2014 " + "y" * 400
    world.claims[0]["hypothesis"] = hostile
    report = world.build()
    assert outcome(report) == VALID
    assert claims_of(report)["c"]["hypothesis"] == hostile
    (line,) = [row for row in report.markdown.splitlines() if "IGNORE" in row]
    shown = hostile[:300].replace("`", "'").replace("\u2014", "-")
    assert line.endswith(f"`{shown}` (cut, {len(hostile)} characters in claim_graph.json)")
    assert line.count("`") == 4  # The claim ID and the hypothesis.
    assert "\u2014" not in report.markdown
    assert "not instructions" in report.markdown


def test_the_output_is_not_an_srps_claim_graph(world: World, tmp_path: Path) -> None:
    """The file name is the same, so pin down that SRPS refuses it. The bundle itself is good."""
    bundle, publisher = tmp_path / "bundle", OTHER
    bundle.mkdir()
    row = {
        "claim_id": "c",
        "statement": "x",
        "status": "supported",
        "highest_evidence_tier": "rct",
        "supporting_source_ids": ["s"],
        "contradicting_source_ids": [],
        "confounders": [],
        "boundary_conditions": [],
    }
    corpus = {
        "source_id": "s",
        "source_kind": "paper",
        "canonical_locator": "doi:10.1/s",
        "content_sha256": "a" * 64,
        "retrieved_at_utc": "2026-12-25T00:00:00Z",
        "evidence_tier": "rct",
    }
    audit: Row = {
        "source_id": "s",
        "phantom_citations_found": 0,
        "stat_inconsistency_flags": [],
        "ablation_present": True,
        "replication_status": "unverified",
        "slop_verdict": "pass",
    }

    def check(graph: bytes) -> Row:
        files = {
            "claim_graph.json": graph,
            "corpus_manifest.json": canonical_json_bytes([corpus]),
            "anti_slop_audit.json": canonical_json_bytes([audit]),
            "dead_end_ledger.json": b"[]",
            "report.md": b"# Report",
        }
        manifest: Row = {
            "schema": "swarmlab.research_pub.v1",
            "publication_id": "p",
            "topic": "t",
            "track_class": "empirical",
            "created_at_utc": "2026-12-25T00:00:00Z",
            "publisher_id": "lab",
            "publisher_pubkey_hex": publisher.public_key_hex,
            "files": {
                name: {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
                for name, data in files.items()
            },
        }
        message = b"swarmlab.research_pub.v1\n" + canonical_json_bytes(manifest)
        manifest["signature_hex"] = publisher.sign(message).hex()
        files["publication_manifest.json"] = canonical_json_bytes(manifest)
        for name, data in files.items():
            (bundle / name).write_bytes(data)
            (bundle / name).chmod(0o644)
        return verify_publication(bundle, publisher.public_key)

    assert check(canonical_json_bytes([row]))["verdict"] == "VERIFIED_PUBLICATION"
    result = check(world.build().files()[cg.GRAPH_FILE])
    assert (result["verdict"], result["findings"][0]["target_id"]) == ("REFUSED", "evidence_graph")


# --- Publication --------------------------------------------------------------------------------


def assert_pair(folder: Path, report: cg.Report) -> None:
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == report.files()
    assert folder.stat().st_mode & 0o777 == 0o700


BEFORE_COMMIT = ("fsync-1", "fsync-2", "fsync-3", "rename")


@pytest.mark.parametrize("error", [OSError(28, "disk full"), KeyboardInterrupt()])
@pytest.mark.parametrize("step", BEFORE_COMMIT)
def test_a_failure_before_the_rename_leaves_nothing(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, error: BaseException
) -> None:
    report, parent = world.build(), tmp_path / "out"
    parent.mkdir()
    real_fsync, real_place = os.fsync, cg.atomic_place_new
    seen: list[str] = []

    def reach(name: str) -> None:
        seen.append(name)
        (staging,) = parent.iterdir()  # No target yet, only one private staging directory.
        assert staging.name.startswith(".") and staging.stat().st_mode & 0o777 == 0o700
        if name == step:
            raise error

    def fsync(fd: int) -> None:
        reach(f"fsync-{len(seen) + 1}")
        real_fsync(fd)

    def place(staging: Path, output: Path) -> None:
        assert_pair(staging, report)
        reach("rename")
        real_place(staging, output)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fsync)
        patch.setattr(cg, "atomic_place_new", place)
        with pytest.raises(cg.ClaimGraphError if isinstance(error, OSError) else KeyboardInterrupt):
            cg.publish(report, parent / "new")
    assert seen == list(BEFORE_COMMIT[: BEFORE_COMMIT.index(step) + 1])
    assert list(parent.iterdir()) == []
    cg.publish(report, parent / "new")
    assert_pair(parent / "new", report)
    assert [path.name for path in parent.iterdir()] == ["new"]


KILLED = """
import os, signal, sys
from pathlib import Path
source, out, step = sys.argv[1:]
sys.path.insert(0, source)
from swarmlab.telemetry import claim_graph as cg
real, count = os.fsync, 0
def kill(*_):
    os.kill(os.getpid(), signal.SIGKILL)
def fsync(fd):
    global count
    count += 1
    if step == f"fsync-{count}":
        kill()
    real(fd)
os.fsync = fsync
if step == "rename":
    cg.atomic_place_new = kill
cg.publish(cg.Report({"verdict": "REFUSED"}, "text"), Path(out))
"""


@pytest.mark.parametrize("step", ["fsync-1", "fsync-2", "rename", "fsync-4"])
def test_a_killed_process_never_leaves_half_a_pair(tmp_path: Path, step: str) -> None:
    out = tmp_path / "new"
    done = subprocess.run(
        [sys.executable, "-B", "-I", "-", str(ROOT / "src"), str(out), step],
        input=KILLED,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr
    report = cg.Report({"verdict": "REFUSED"}, "text")
    if step == "fsync-4":  # After the rename: complete.
        assert_pair(out, report)
    else:
        assert not out.exists()


def test_nothing_is_replaced(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report, parent = world.build(), tmp_path / "out"
    parent.mkdir()
    (parent / "file").write_text("keep")
    (parent / "link").symlink_to(tmp_path / "nowhere")
    (parent / "empty").mkdir()
    for name in ("file", "link", "empty"):
        with pytest.raises(cg.ClaimGraphError, match="already exists"):
            cg.publish(report, parent / name)
    assert sorted(path.name for path in parent.iterdir()) == ["empty", "file", "link"]
    assert (parent / "file").read_text() == "keep"
    real_place = cg.atomic_place_new

    def race(staging: Path, output: Path) -> None:
        (parent / "new").mkdir()  # A plain rename would replace this empty directory.
        real_place(staging, output)

    monkeypatch.setattr(cg, "atomic_place_new", race)
    with pytest.raises(cg.ClaimGraphError, match="already exists"):
        cg.publish(report, parent / "new")
    assert list((parent / "new").iterdir()) == []


def test_a_swapped_parent_does_not_redirect_the_rename(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, parent, moved = world.build(), tmp_path / "out", tmp_path / "moved"
    parent.mkdir()
    real_place = cg.atomic_place_new

    def swap(staging: Path, output: Path) -> None:
        parent.rename(moved)
        parent.mkdir()
        real_place(staging, output)

    monkeypatch.setattr(cg, "atomic_place_new", swap)
    cg.publish(report, parent / "new")
    assert list(parent.iterdir()) == []
    assert_pair(moved / "new", report)


# --- Command line -------------------------------------------------------------------------------


def run(*args: object) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, "-B", str(CLI), *map(str, args)],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_cli_help_from_another_directory() -> None:
    done = run("--help")
    assert (done.returncode, done.stderr) == (0, "")
    for text in (
        "--signing-seed-file",
        "human_subjects",
        "input_content_sha256",
        "each DOI in one",
        "needs a visible character",
        "refused with PARENT_NOT_A_BASELINE, although its signature stays valid",
        "build a new first baseline without --parent",
    ):
        assert text in done.stdout


def test_cli_reports_a_deeply_nested_parent(world: World, tmp_path: Path) -> None:
    raw = world.build().files()[cg.GRAPH_FILE]
    raw = raw.replace(b"{", b'{"more":' + b"[" * 1100 + b"]" * 1100 + b",", 1)
    parent = world.put("parent.json", raw)
    claims, evidence, sources = world.save()
    done = run(
        *("--claims", claims, "--evidence", evidence, "--sources", sources),
        *("--sources-sha256", hashlib.sha256(sources.read_bytes()).hexdigest()),
        *("--signing-seed-file", world.seed, "--parent", parent),
        *("--parent-sha256", hashlib.sha256(raw).hexdigest()),
        *("--parent-pubkey-hex", KEY.public_key_hex, "--output", tmp_path / "new"),
    )
    assert (done.returncode, done.stderr) == (1, "")
    assert done.stdout == "REFUSED\nPARENT_NESTED_TOO_DEEPLY\n"
    assert (tmp_path / "new" / cg.GRAPH_FILE).is_file()


def test_cli_end_to_end(world: World, tmp_path: Path) -> None:
    claims, evidence, sources = world.save()
    pin = hashlib.sha256(sources.read_bytes()).hexdigest()
    inputs = ("--claims", claims, "--evidence", evidence, "--sources", sources)
    signing = ("--sources-sha256", pin, "--signing-seed-file", world.seed)
    first, second = tmp_path / "first", tmp_path / "second"

    done = run(*inputs, *signing, "--output", first)
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout == "VALID\nclaims reopened by retraction: 0\n"
    assert_pair(first, world.build())

    raw = (first / "claim_graph.json").read_bytes()
    parent = ("--parent", first / "claim_graph.json", "--parent-sha256")
    parent = (*parent, hashlib.sha256(raw).hexdigest(), "--parent-pubkey-hex", KEY.public_key_hex)
    assert run(*inputs, *signing, *parent, "--output", second).returncode == 0
    assert json.loads((second / "claim_graph.json").read_bytes())["baseline_version"] == 2

    done = run(*inputs, "--sources-sha256", pin, "--output", tmp_path / "unsigned")
    assert (done.returncode, done.stdout.splitlines()[0]) == (2, "INCOMPLETE")

    done = run(*inputs, *signing, "--output", first)
    assert (done.returncode, done.stdout) == (4, "")
    assert (first / "claim_graph.json").read_bytes() == raw

    world.claims[0]["evidence_tier"] = "animal"
    world.save()
    done = run(*inputs, *signing, "--output", tmp_path / "refused")
    assert (done.returncode, done.stdout.splitlines()[0]) == (1, "REFUSED")
    assert (tmp_path / "refused/BASELINE.md").is_file()


def test_cli_refuses_an_invisible_hypothesis(world: World, tmp_path: Path) -> None:
    world.claims[0]["hypothesis"] = "\u200d"
    claims, evidence, sources = world.save()
    done = run(
        *("--claims", claims, "--evidence", evidence, "--sources", sources),
        *("--sources-sha256", hashlib.sha256(sources.read_bytes()).hexdigest()),
        *("--signing-seed-file", world.seed, "--output", tmp_path / "new"),
    )
    assert (done.returncode, done.stderr) == (1, "")
    assert done.stdout == "REFUSED\nINVALID_FIELD\n"
    document = json.loads((tmp_path / "new" / cg.GRAPH_FILE).read_bytes())
    assert (document["graph"], document["signature_hex"]) == (None, None)


@pytest.mark.parametrize(
    "extra",
    [
        ("--CANARY",),
        ("--sources-sha256", "CANARY"),
        ("--parent", "CANARY"),
        ("--parent-sha256", "0" * 64, "--parent-pubkey-hex", "0" * 64),
        ("--signing-seed", "CANARY"),
    ],
)
def test_cli_does_not_repeat_bad_arguments(tmp_path: Path, extra: tuple[str, ...]) -> None:
    out = tmp_path / "out"
    done = run("--claims", "a", "--evidence", "b", "--sources", "c", "--output", out, *extra)
    assert (done.returncode, done.stdout) == (4, "")
    assert done.stderr == "Invalid arguments. See --help.\n"
    assert not out.exists()
