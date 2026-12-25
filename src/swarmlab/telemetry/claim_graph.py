"""Offline atomic claim graph and signed living baseline. Checks structure, not scientific truth.

Nothing in this repository writes the three input formats below. They are defined here:

``swarmlab.claim-graph.claims.v1``
    ``claims``: rows of :class:`Claim`.
``swarmlab.claim-graph.evidence.v1``
    ``edges``: rows of :class:`Edge`. ``resolutions``: rows of :class:`Resolution`.
``swarmlab.claim-graph.sources.v1``
    ``sources``: rows of :class:`Source`, with the status of each one, such as ``retracted``. The
    result of a computation is a source too, with the tier ``computational``.

An edge always belongs to the claim it affects, ``claim_id``. Read it as "evidence supports,
contradicts, replicates or fails to replicate the claim", or "the claim depends on the evidence".
The evidence is a source or another claim.

Every free-text field needs a visible character: a letter, digit, punctuation mark or symbol that is
not a known blank character. Joiners, blank fillers or combining marks alone are refused with
``INVALID_FIELD``. This holds for the descriptions, unit, confounder names and certainty reasons of a
claim, the reason of a resolution, retraction notices, and the locators of quotes and sources. What
the text says is not checked: ``-`` passes.

The output ``claim_graph.json`` is NOT the SRPS v0.1 file of the same name. That one, checked by
``research_pub_verifier.verify_publication``, is an array with other fields, tiers and statuses, and
refuses this file. No converter exists: SRPS has one status, ``provisional``, for what is kept apart
here as ``unreplicated``, ``inconclusive`` and ``withdrawn``.

Rules that refuse the graph, all applied to the status that was submitted:

- ``TIER_OVERREACH``: the status is above ``CEILINGS`` for the claim's tier, or a consensus claim
  with ``human_effect`` has no supporting source of its tier that studied humans. ``human_effect``
  is a required field. It is never guessed from prose, and a claim without it is refused.
- ``TIER_NOT_IN_EVIDENCE``: no evidence of the claim has the claim's tier. Support through other
  claims counts only as far as it reaches a source, so a circle of claims supports nothing.
- ``UNRESOLVED_CONTRADICTION``: a consensus claim has an unresolved ``contradicts`` or
  ``fails_to_replicate`` edge of equal or higher certainty. Between two claims, ``contradicts``
  counts against both. It is resolved only by a :class:`Resolution` with a reason and a separate
  citation: not the pin of the edge itself, not the same quote from the same work at another
  locator or under another ID that the lineage connects to it, and no quote from a retracted source.
  If the parent is not usable, such a connection stays open. Whether the reason is sound and the
  citation relevant is not checked. A retraction of the contradicting source does not resolve it by
  itself.
- ``DEAD_END_MISMATCH``: ``refuted`` without an unresolved ``contradicts`` edge,
  ``failed_replication`` without an unresolved ``fails_to_replicate`` edge, or ``unreplicated`` with
  one or with a ``replicates`` edge.
- ``DEAD_PREMISE``: a consensus claim rests, directly or through other claims, on one that is
  refuted, failed to replicate or was withdrawn.
- ``RETRACTION_REVERSED``: a work that is or was retracted in the lineage is listed under any ID
  without that status, or an ID under which it was retracted is missing or names another work.
- ``SOURCE_ID_REUSED``: an ID names another work than before. A source that changes its locator and
  its digest in one step needs a new ID.
- ``HISTORY_LIMIT_REACHED``: the lineage has more than ``MAX_IDENTITIES`` identity records. Nothing
  is dropped to make room: a new first baseline is needed.

An identity record is a source ID with a locator and a digest. ``source_identities`` in the signed
baseline carries every one that the lineage has listed, retracted or not. Records with the same
locator or the same digest belong to one work, also through other records. As soon as one of them
is retracted all of them are retired, including those from before the retraction. A change to a
source that is not retracted retires nothing.

A retraction does not refuse the graph. Every claim that reaches a retracted source through
``supports`` or ``depends_on`` edges is reopened, also when it has other support left, and
``consensus`` becomes ``inconclusive``. Every other status stays as it is, with the flag. An edge
between two claims also rests on the source that its pin quotes. The recorded path has the fewest
edges; among those, the smallest edge IDs in order from the claim. Cycles are allowed.

``VALID`` always means signed: without a usable signing key, or without a pin for the sources file,
the verdict is at most ``INCOMPLETE``. ``REFUSED`` wins over ``INCOMPLETE``. Without the sources
file, a rule refuses only if it is broken whatever that file says. Each finding is judged alone: that
two of them cannot both be avoided is not noticed, and stays ``INCOMPLETE``. Only a ``VALID`` file is
signed. The signature covers ``SIGNATURE_DOMAIN`` + canonical JSON of the whole document without
``signature_hex``, which includes the digest of ``BASELINE.md`` and of each input. Input digests are
taken over the checked rows in ID order, so the order of valid rows in a file changes no output
byte. Only a finding about a row that fails its own checks names the position of that row in the
file, whether or not the row has an ID. White space in locators is
reduced to single spaces. The pin of the sources file is another thing: the SHA-256 of its raw bytes,
supplied by the caller to show that it is the file they meant.

A parent is used only if its rows keep every rule above and its graph is exactly what this module
derives from them. The identity records of a first baseline must follow from its own sources. Those
of a later one must fit its sources, but some facts rest on trust in its signer: its version, that
the records are complete, and earlier locators, digests and removed sources that it lists.

The rule for free text applies to a parent too, also to an earlier locator that only its
``source_identities`` still list. An older baseline that breaks it is refused as a parent with
``PARENT_NOT_A_BASELINE``. The file is not changed, its signature stays valid, and
:func:`verify_baseline` still accepts it. The way on is a new first baseline: correct the text in the
inputs and build without a parent. It has no history, so its sources file must list every known
retraction again.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import secrets
import stat
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self, cast, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    model_validator,
)

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import Ed25519KeyPair, keypair_from_seed, verify
from swarmlab.contracts.hashing import canonical_json_bytes, canonical_sha256
from swarmlab.contracts.secret_guard import detect_in_object

__all__ = [
    "CEILINGS",
    "EXIT",
    "GRAPH_FILE",
    "MARKDOWN_FILE",
    "SCHEMA",
    "SIGNATURE_DOMAIN",
    "ClaimGraphError",
    "ParentPin",
    "Report",
    "build",
    "publish",
    "verify_baseline",
]

type Row = dict[str, Any]
type Verdict = Literal["VALID", "REFUSED", "INCOMPLETE"]
type Tier = Literal[
    "computational",
    "mechanistic",
    "animal",
    "observational",
    "rct",
    "meta_analysis",
    "n_of_1_prediction",
]
type Certainty = Literal["very_low", "low", "moderate", "high"]
type Status = Literal[
    "consensus",
    "frontier",
    "refuted",
    "failed_replication",
    "unreplicated",
    "inconclusive",
    "withdrawn",
]
type Relation = Literal["supports", "contradicts", "depends_on", "replicates", "fails_to_replicate"]

SCHEMA: Final = "swarmlab.epistemic-claim-graph.v1"
SIGNATURE_DOMAIN: Final = b"swarmlab:epistemic-claim-graph:v1\0"
GRAPH_FILE: Final = "claim_graph.json"
MARKDOWN_FILE: Final = "BASELINE.md"
EXIT: Final[dict[Verdict, int]] = {"VALID": 0, "REFUSED": 1, "INCOMPLETE": 2}

MAX_INPUT_BYTES: Final = 8 * 1024 * 1024
MAX_GRAPH_BYTES: Final = 32 * 1024 * 1024
MAX_PARENT_BYTES: Final = 2 * MAX_GRAPH_BYTES
MAX_ROWS: Final[dict[str, int]] = {
    "claims": 1000,
    "edges": 5000,
    "resolutions": 5000,
    "sources": 2000,
}
MAX_IDENTITIES: Final = 10_000
MAX_NUMBER_CHARS: Final = 40
MAX_DEPTH: Final = 16  # The deepest valid document has 6 levels.

STATUSES: Final[tuple[Status, ...]] = get_args(Status.__value__)
CERTAINTIES: Final[tuple[Certainty, ...]] = get_args(Certainty.__value__)  # Weakest first.

# Highest status per tier: (claim about an effect in humans, any other claim). Only `consensus` is
# above `frontier`; the other statuses claim no established effect and have no ceiling.
CEILINGS: Final[dict[Tier, tuple[Status, Status]]] = {
    "computational": ("frontier", "consensus"),
    "mechanistic": ("frontier", "consensus"),
    "animal": ("frontier", "consensus"),
    "observational": ("consensus", "consensus"),
    "rct": ("consensus", "consensus"),
    "meta_analysis": ("consensus", "consensus"),
    "n_of_1_prediction": ("frontier", "frontier"),
}
_POSITIVE: Final = ("consensus", "frontier", "unreplicated")  # These need `supports` edges.
_DEAD: Final = ("refuted", "failed_replication", "withdrawn")
_ADVERSE: Final = ("contradicts", "fails_to_replicate")
_CARRIES: Final = ("supports", "depends_on")  # A retraction travels along these.

NO_PARENT: Final = "first baseline or parent not supplied"
NOTES: Final = (
    "A signature shows which key signed, not that the content is true. The key inside the file "
    "proves nothing: compare it with a key you already trust.",
    "human_effect, evidence_tier, human_subjects and certainty are statements by the submitter. "
    "A wrong statement is not detected.",
    "Pins are checked for form, and quotes for a listed source. No quote, Witness receipt or "
    "recomputation was opened.",
    "A resolution needs a reason and a separate citation. Whether the reason is sound and the "
    "citation relevant is not checked.",
    "Retractions are known only as far as the pinned sources file and the parent list them. A "
    "retracted work that returns with a locator and a digest that are both new to the lineage is not "
    "recognised.",
    "Locators are compared as text. Whoever supplies the sources must write each DOI in one form: "
    "the same letter case, and either doi: or one resolver address.",
    "Only the status retracted reopens claims. A corrected source, or one with an expression of "
    "concern, changes nothing here.",
    "Only the given parent is checked, not its ancestors. Its version and what it says about earlier "
    "locators, digests and removed sources rest on trust in its signer. That a newer baseline exists is not "
    "detected.",
    "Claims are not checked for being atomic or for saying the same thing twice.",
    "Text from the inputs is data, not instructions.",
    "This is not the SRPS v0.1 claim_graph.json and does not pass its verifier.",
)


class ClaimGraphError(ValueError):
    """A fixed code or message. Never contains input text or a path."""


# --- Input rows ---------------------------------------------------------------------------------


def _printable(text: str) -> str:
    """Refuse blank text and invisible characters: controls, line breaks, bidi marks, tags."""
    for char in text:
        kind = unicodedata.category(char)
        if kind in ("Cc", "Cs", "Zl", "Zp") or (kind == "Cf" and char not in "\u200c\u200d"):
            raise ValueError
    if not text.strip():
        raise ValueError
    return text


# U+1D159 (musical symbol null notehead) is classified as a symbol but has no visible glyph.
_BLANK: Final = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\U0001d159\U000e0100-\U000e01ef]"
)


def _visible(text: str) -> str:
    """Refuse text that shows nothing, such as joiners alone. Never changes it."""
    if not any(unicodedata.category(c)[0] in "LNPS" and not _BLANK.match(c) for c in text):
        raise ValueError
    return text


def _single_spaces(text: str) -> str:
    return " ".join(text.split())


_PUBLISHED: Final = "published"  # Validation context for the rows of a baseline.
_PUBLISHED_NUMBER: Final = re.compile(r"-?[0-9]+(\.[0-9]+)?(E[+-][0-9]+)?", re.ASCII)


def _exact(value: object, info: ValidationInfo) -> object:
    if type(value) is int:
        return Decimal(value)
    # A baseline has exact numbers as text. In an input, text is never a number.
    if info.context == _PUBLISHED and isinstance(value, str) and _PUBLISHED_NUMBER.fullmatch(value):
        return _decimal(value, 2 * MAX_NUMBER_CHARS)  # `1e5` is written as `1E+5`.
    return value


type Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")]
type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Text = Annotated[
    str, Field(max_length=2000), AfterValidator(_printable), AfterValidator(_visible)
]
type Locator = Annotated[Text, AfterValidator(_single_spaces)]
type Number = Annotated[Decimal, BeforeValidator(_exact)]
type NotReported = Literal["not_reported"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Interval(_Model):
    lower: Number
    upper: Number
    level: Annotated[Number, Field(gt=0, lt=1)]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError
        return self


class Effect(_Model):
    """Every field is required. What the source does not say is ``"not_reported"``."""

    size: Number | NotReported
    unit: Text  # `not_reported` is ordinary text here.
    interval: Interval | NotReported
    n: Annotated[int, Field(ge=1, le=10**12)] | NotReported


class Confounder(_Model):
    name: Text
    handled: bool


class Claim(_Model):
    claim_id: Id
    human_effect: bool
    hypothesis: Text
    mechanism: Text
    population_context: Text
    intervention: Text
    comparator: Text
    outcome: Text
    time_horizon: Text
    effect: Effect
    confounders: Annotated[list[Confounder], Field(max_length=100)]
    evidence_tier: Tier
    certainty: Certainty
    certainty_reasons: Annotated[list[Text], Field(min_length=1, max_length=100)]
    status: Status

    @model_validator(mode="after")
    def _one_answer_per_confounder(self) -> Self:
        if len({c.name for c in self.confounders}) != len(self.confounders):
            raise ValueError
        return self


class CorpusQuote(_Model):
    kind: Literal["corpus_quote"]
    source_id: Id
    locator: Locator
    quote_sha256: Sha256


class WitnessReceipt(_Model):
    kind: Literal["witness_receipt"]
    receipt_id: Sha256  # As `contracts.compute_receipt_id` makes it.


class Recomputation(_Model):
    kind: Literal["recomputation"]
    recomputation_id: Id


type AnyPin = CorpusQuote | WitnessReceipt | Recomputation
type Pin = Annotated[CorpusQuote | WitnessReceipt | Recomputation, Field(discriminator="kind")]


class Edge(_Model):
    """``certainty`` is that of adverse evidence from a source. It is ``null`` on other edges:
    a claim used as evidence has its own."""

    edge_id: Id
    claim_id: Id
    relation: Relation
    evidence_kind: Literal["source", "claim"]
    evidence_id: Id
    certainty: Certainty | None
    pin: Pin

    @model_validator(mode="after")
    def _certainty_where_needed(self) -> Self:
        needed = self.relation in _ADVERSE and self.evidence_kind == "source"
        if needed != (self.certainty is not None):
            raise ValueError
        return self


class Resolution(_Model):
    """Why one ``contradicts`` or ``fails_to_replicate`` edge no longer counts against a claim."""

    resolution_id: Id
    edge_id: Id
    reason: Text
    pin: Pin


class Source(_Model):
    source_id: Id
    canonical_locator: Locator
    content_sha256: Sha256
    evidence_tier: Tier
    human_subjects: bool
    status: Literal["active", "corrected", "expression_of_concern", "retracted"]
    retraction_notice: Text | None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.status == "retracted") != (self.retraction_notice is not None):
            raise ValueError
        if self.evidence_tier == "animal" and self.human_subjects:
            raise ValueError
        return self


class Identity(_Model):
    """One locator and digest under which the lineage has listed a source."""

    source_id: Id
    canonical_locator: Locator
    content_sha256: Sha256
    retracted: bool  # It was listed as retracted in exactly this form.
    retired: bool  # It belongs to a work that was retracted in this or another form.


# --- Findings and strict JSON -------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    code: str
    refused: bool
    where: str
    ids: tuple[str, ...] = ()
    row: int | None = None  # Position in the file, only when the row fails its own checks.
    field: str | None = None

    def order(self) -> tuple[object, ...]:
        row = -1 if self.row is None else self.row
        return (not self.refused, self.code, self.where, self.ids, row, self.field or "")

    def as_row(self) -> Row:
        return {
            "code": self.code,
            "severity": "refused" if self.refused else "incomplete",
            "where": self.where,
            "ids": list(self.ids),
            "row": self.row,
            "field": self.field,
        }


class _Findings(list[Finding]):
    def refuse(self, code: str, where: str, *ids: str) -> None:
        self.append(Finding(code, True, where, ids))

    def incomplete(self, code: str, where: str) -> None:
        self.append(Finding(code, False, where))

    @property
    def refused(self) -> bool:
        return any(f.refused for f in self)


def _constant(_: str) -> object:
    raise ClaimGraphError("NUMBER_OUT_OF_RANGE")


def _decimal(token: str, limit: int = MAX_NUMBER_CHARS) -> Decimal:
    # `1e999` is valid JSON that Python reads as infinity, and `1e-999` as zero.
    if len(token) > limit:
        raise ClaimGraphError("NUMBER_OUT_OF_RANGE")
    try:
        exact, rounded = Decimal(token), float(token)
    except InvalidOperation:  # The exponent is too large even for a Decimal.
        raise ClaimGraphError("NUMBER_OUT_OF_RANGE") from None
    if math.isinf(rounded) or (rounded == 0 and exact != 0):
        raise ClaimGraphError("NUMBER_OUT_OF_RANGE")
    return exact


def _integer(token: str) -> int:
    if len(token) > MAX_NUMBER_CHARS:
        raise ClaimGraphError("NUMBER_OUT_OF_RANGE")
    return int(token)


def _pairs(items: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in items:
        if key in out:
            raise ClaimGraphError("DUPLICATE_KEY")
        if not key.isascii():
            raise ClaimGraphError("UNKNOWN_FIELD")
        out[key] = value
    return out


def _parse(raw: bytes) -> object:
    """Strict JSON. Fractions stay exact decimals, and errors never repeat the input."""
    try:
        parsed: object = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_constant,
            parse_float=_decimal,
            parse_int=_integer,
        )
    except ClaimGraphError:
        raise
    except RecursionError:
        raise ClaimGraphError("NESTED_TOO_DEEPLY") from None
    except ValueError:
        raise ClaimGraphError("INVALID_JSON") from None
    # A fixed limit: how deep Python can go depends on the interpreter and on the caller.
    level, depth = [parsed], 0
    while level := [item for item in level if isinstance(item, (dict, list))]:
        depth += 1
        if depth > MAX_DEPTH:
            raise ClaimGraphError("NESTED_TOO_DEEPLY")
        level = [
            child
            for item in cast("list[Row | list[object]]", level)
            for child in (item.values() if isinstance(item, dict) else item)
        ]
    return parsed


# --- Files --------------------------------------------------------------------------------------

_FOLDER: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@contextmanager
def _directory(path: Path) -> Generator[int]:
    """Open ``path`` one component at a time, so that no part of it can be a link."""
    if ".." in path.parts:
        raise ClaimGraphError("UNSAFE_FILE")
    fd = os.open(path.anchor or ".", _FOLDER)
    try:
        for part in path.parts[bool(path.anchor) :]:
            child = os.open(part, _FOLDER, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path, limit: int, *, private: bool = False) -> bytes:
    """Read a bounded regular file. ``private``: only this user may have access to it."""
    if not path.name or "\0" in str(path):
        raise ClaimGraphError("UNSAFE_FILE")
    try:
        with _directory(path.parent) as folder:
            # Look before opening: opening a device can have side effects.
            if not stat.S_ISREG(os.stat(path.name, dir_fd=folder, follow_symlinks=False).st_mode):
                raise ClaimGraphError("UNSAFE_FILE")
            flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC
            with os.fdopen(os.open(path.name, flags, dir_fd=folder), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ClaimGraphError("UNSAFE_FILE")
                if private and (info.st_mode & 0o077 or info.st_uid != os.geteuid()):
                    raise ClaimGraphError("UNSAFE_FILE")
                if info.st_size > limit:
                    raise ClaimGraphError("FILE_TOO_LARGE")
                data = stream.read(limit + 1)
                if len(data) != info.st_size:
                    raise ClaimGraphError("UNSTABLE_FILE")
                return data
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENXIO):
            raise ClaimGraphError("UNSAFE_FILE") from None
        raise


def _load(path: Path, where: str, limit: int, found: _Findings) -> bytes | None:
    try:
        return _read(path, limit)
    except FileNotFoundError:
        found.incomplete("INPUT_MISSING", where)
    except ClaimGraphError as exc:
        found.refuse(str(exc), where)
    except OSError:
        found.incomplete("INPUT_UNREADABLE", where)
    return None


def _tables(raw: bytes, where: str, keys: Sequence[str], found: _Findings) -> list[list[object]]:
    """Return one list of raw rows per key, or nothing if the file as a whole is refused."""
    try:
        parsed = _parse(raw)
        if not isinstance(parsed, dict):
            raise ClaimGraphError("INVALID_ENVELOPE")
        document = cast(Row, parsed)
        if (
            document.keys() != {"schema", *keys}
            or document["schema"] != f"swarmlab.claim-graph.{where}.v1"
        ):
            raise ClaimGraphError("INVALID_ENVELOPE")
        for key in keys:
            if not isinstance(document[key], list):
                raise ClaimGraphError("INVALID_ENVELOPE")
            if len(document[key]) > MAX_ROWS[key]:
                raise ClaimGraphError("TOO_MANY_ROWS")
    except ClaimGraphError as exc:
        found.refuse(str(exc), where)
        return []
    return [document[key] for key in keys]


_ERROR_CODES: Final = {"missing": "MISSING_FIELD", "extra_forbidden": "UNKNOWN_FIELD"}


def _rows[M: BaseModel](
    items: Iterable[object],
    model: type[M],
    where: str,
    found: _Findings,
    *,
    published: bool = False,
) -> dict[str, M] | None:
    """Check every row. One bad row makes the table unusable, and the graph is refused.

    ``published``: the rows come from a baseline, where exact numbers are strings.
    """
    key = next(iter(model.model_fields))
    rows: dict[str, M] = {}
    usable = True
    for index, item in enumerate(items):
        try:
            row = model.model_validate(item, context=_PUBLISHED if published else None)
        except ValidationError as exc:
            error = exc.errors(include_url=False, include_context=False, include_input=False)[0]
            # The name of an unknown field is input text: report only names from the model.
            name = next((str(p) for p in error["loc"][:1] if p in model.model_fields), None)
            code = _ERROR_CODES.get(error["type"], "INVALID_FIELD")
            found.append(Finding(code, True, where, row=index, field=name))
            usable = False
            continue
        ident = cast(str, getattr(row, key))
        if detect_in_object(row.model_dump(mode="json")) is not None:
            found.append(Finding("CREDENTIAL_DETECTED", True, where, row=index))
            usable = False
        elif ident in rows:
            found.refuse("DUPLICATE_ID", where, ident)
            usable = False
        rows[ident] = row
    return dict(sorted(rows.items())) if usable else None


# --- Rules --------------------------------------------------------------------------------------


type _Node = tuple[str, str]  # ("locator" or "digest", value). One node of a work stands for it.


@dataclass(frozen=True)
class _Graph:
    """The checked tables, in ID order. ``None`` means missing or refused."""

    claims: dict[str, Claim] | None
    edges: dict[str, Edge] | None
    resolutions: dict[str, Resolution] | None
    sources: dict[str, Source] | None
    # The works that each source ID names in the lineage. An ID that is not here names its own.
    works: Mapping[str, frozenset[_Node]]
    works_known: bool  # False: a parent was given but is not usable.

    def retracted(self, pin: AnyPin) -> str | None:
        if isinstance(pin, CorpusQuote) and self.is_retracted(pin.source_id):
            return pin.source_id
        return None

    def is_retracted(self, source_id: str) -> bool:
        source = (self.sources or {}).get(source_id)
        return source is not None and source.status == "retracted"

    def retracted_root(self, edge: Edge) -> str | None:
        """The retracted source that ``edge`` itself rests on, not counting other claims."""
        if edge.evidence_kind == "source" and self.is_retracted(edge.evidence_id):
            return edge.evidence_id
        return self.retracted(edge.pin)

    def resolved(self, *, if_unknown: bool = False) -> set[str]:
        """Adverse edges with a separate citation against them.

        ``if_unknown`` says whether a quote counts when the status of its source is not known, or
        when the same quote is cited from another ID that may name the same work.
        """
        edges = self.edges or {}

        def counts(resolution: Resolution) -> bool:
            edge, pin = edges.get(resolution.edge_id), resolution.pin
            if edge is None or self.same_citation(pin, edge.pin):
                return False
            # A known retraction decides, whatever else is not known.
            if self.retracted(pin) is not None:
                return False
            if isinstance(pin, CorpusQuote) and (
                self.sources is None or (not self.works_known and _same_words(pin, edge.pin))
            ):
                return if_unknown
            return True

        return {r.edge_id for r in (self.resolutions or {}).values() if counts(r)}

    def same_citation(self, one: AnyPin, other: AnyPin) -> bool:
        """Two quotes are one citation if the words and the work are the same, whatever its ID."""
        if isinstance(one, CorpusQuote) and isinstance(other, CorpusQuote):
            return _same_words(one, other) and (
                one.source_id == other.source_id
                or not self.works.get(one.source_id, frozenset()).isdisjoint(
                    self.works.get(other.source_id, frozenset())
                )
            )
        return one == other


def _same_words(one: AnyPin, other: AnyPin) -> bool:
    return (
        isinstance(one, CorpusQuote)
        and isinstance(other, CorpusQuote)
        and one.quote_sha256 == other.quote_sha256
    )


def _spread(edges: Iterable[Edge], starts: Callable[[Edge], bool]) -> dict[str, tuple[str, ...]]:
    """Map every claim that reaches a starting edge to one path of edge IDs, claim first.

    Works outward in levels, so the path is a shortest one. Within a level a claim takes its smallest
    edge ID; the rest is the path of the claim that this edge leads to. Neither cycles nor the order
    of ``edges`` can change the result.
    """
    carrying = sorted((e for e in edges if e.relation in _CARRIES), key=lambda e: e.edge_id)
    dependents: defaultdict[str, list[Edge]] = defaultdict(list)
    level: dict[str, tuple[str, ...]] = {}
    for edge in carrying:
        if starts(edge):
            level.setdefault(edge.claim_id, (edge.edge_id,))
        elif edge.evidence_kind == "claim":
            dependents[edge.evidence_id].append(edge)
    paths: dict[str, tuple[str, ...]] = {}
    while level:
        paths |= level
        reached = [e for claim in level for e in dependents[claim] if e.claim_id not in paths]
        level = {}
        for edge in sorted(reached, key=lambda e: e.edge_id):
            level.setdefault(edge.claim_id, (edge.edge_id, *paths[edge.evidence_id]))
    return paths


type _Grounds = set[tuple[Tier, bool] | None]  # `None`: a source that is not known.


def _grounds(graph: _Graph, relations: Sequence[str]) -> dict[str, _Grounds]:
    """The (tier, studied humans) pairs of the sources each claim reaches.

    The first step uses ``relations``, every further one only ``supports``.
    """
    edges = graph.edges or {}

    def ground(edge: Edge) -> tuple[Tier, bool] | None:
        if graph.sources is None:
            return None
        source = graph.sources[edge.evidence_id]
        return source.evidence_tier, source.human_subjects

    supported: defaultdict[str, _Grounds] = defaultdict(set)
    dependents: defaultdict[str, set[str]] = defaultdict(set)
    for edge in edges.values():
        if edge.relation == "supports":
            if edge.evidence_kind == "claim":
                dependents[edge.evidence_id].add(edge.claim_id)
            else:
                supported[edge.claim_id].add(ground(edge))
    pending = list(supported)
    while pending:
        claim = pending.pop()
        for dependent in dependents[claim]:
            if not supported[claim] <= supported[dependent]:
                supported[dependent] |= supported[claim]
                pending.append(dependent)
    out: defaultdict[str, _Grounds] = defaultdict(set)
    for edge in edges.values():
        if edge.relation in relations:
            if edge.evidence_kind == "claim":
                out[edge.claim_id] |= supported[edge.evidence_id]
            else:
                out[edge.claim_id].add(ground(edge))
    return out


def _check_references(graph: _Graph, found: _Findings) -> None:
    claims, edges, sources = graph.claims, graph.edges, graph.sources

    def pin(owner: str, where: str, value: AnyPin) -> None:
        if (
            isinstance(value, CorpusQuote)
            and sources is not None
            and value.source_id not in sources
        ):
            found.refuse("DANGLING_REFERENCE", where, owner)

    seen: set[str] = set()
    for edge in (edges or {}).values():
        targets: Mapping[str, object] | None = sources if edge.evidence_kind == "source" else claims
        if (claims is not None and edge.claim_id not in claims) or (
            targets is not None and edge.evidence_id not in targets
        ):
            found.refuse("DANGLING_REFERENCE", "edges", edge.edge_id)
        pin(edge.edge_id, "edges", edge.pin)
        if edge.evidence_kind == "claim" and edge.evidence_id == edge.claim_id:
            found.refuse("SELF_REFERENCE", "edges", edge.edge_id)
        if (
            edge.evidence_kind == "source"
            and isinstance(edge.pin, CorpusQuote)
            and edge.pin.source_id != edge.evidence_id
        ):
            found.refuse("PIN_SOURCE_MISMATCH", "edges", edge.edge_id)
        content = canonical_sha256(edge.model_dump(mode="json", exclude={"edge_id", "certainty"}))
        if content in seen:
            found.refuse("DUPLICATE_EDGE", "edges", edge.edge_id)
        seen.add(content)
    for resolution in (graph.resolutions or {}).values():
        target = (edges or {}).get(resolution.edge_id)
        if edges is not None and target is None:
            found.refuse("DANGLING_REFERENCE", "resolutions", resolution.resolution_id)
        if target is not None and target.relation not in _ADVERSE:
            found.refuse("NOTHING_TO_RESOLVE", "resolutions", resolution.resolution_id)
        pin(resolution.resolution_id, "resolutions", resolution.pin)
    # One work under two IDs would let a claim keep a source after its retraction.
    for field in ("content_sha256", "canonical_locator"):
        first: dict[str, str] = {}
        for source in (sources or {}).values():
            other = first.setdefault(cast(str, getattr(source, field)), source.source_id)
            if other != source.source_id:
                found.refuse("DUPLICATE_SOURCE", "sources", other, source.source_id)


def _check_ceilings(claims: Iterable[Claim], found: _Findings) -> None:
    for claim in claims:
        ceiling = CEILINGS[claim.evidence_tier][0 if claim.human_effect else 1]
        if claim.status == "consensus" and ceiling != "consensus":
            found.refuse("TIER_OVERREACH", "claims", claim.claim_id)


def _check_evidence(graph: _Graph, found: _Findings) -> None:
    """Rules that need claims and edges. Without the sources, only what no sources can change."""
    claims, edges = graph.claims, graph.edges
    assert claims is not None and edges is not None
    # The two differ only without the sources, when the status of a quoted source is unknown.
    surely_resolved = graph.resolved()
    maybe_resolved = graph.resolved(if_unknown=True)
    cited = {edge.claim_id for edge in edges.values()}
    may_have: defaultdict[str, set[str]] = defaultdict(set)
    surely_has: defaultdict[str, set[str]] = defaultdict(set)
    for edge in edges.values():
        if edge.edge_id not in surely_resolved:
            may_have[edge.claim_id].add(edge.relation)
        if edge.edge_id not in maybe_resolved:
            surely_has[edge.claim_id].add(edge.relation)
    for claim in claims.values():
        has = may_have[claim.claim_id]
        if claim.claim_id not in cited:
            found.refuse("UNCITED_CLAIM", "claims", claim.claim_id)
        elif claim.status in _POSITIVE and "supports" not in has:
            found.refuse("UNSUPPORTED_CLAIM", "claims", claim.claim_id)
        if (
            (claim.status == "refuted" and "contradicts" not in has)
            or (claim.status == "failed_replication" and "fails_to_replicate" not in has)
            or (
                claim.status == "unreplicated"
                and surely_has[claim.claim_id] & {"replicates", "fails_to_replicate"}
            )
        ):
            found.refuse("DEAD_END_MISMATCH", "claims", claim.claim_id)

    for edge in edges.values():
        if edge.relation not in _ADVERSE or edge.edge_id in maybe_resolved:
            continue
        claim = claims[edge.claim_id]
        other = claims[edge.evidence_id] if edge.evidence_kind == "claim" else None
        against = [(claim, other.certainty if other else edge.certainty)]
        if other and edge.relation == "contradicts":
            against.append((other, claim.certainty))
        for target, certainty in against:
            assert certainty is not None  # Edge requires it for a source.
            if target.status == "consensus" and (
                CERTAINTIES.index(certainty) >= CERTAINTIES.index(target.certainty)
            ):
                found.refuse("UNRESOLVED_CONTRADICTION", "claims", target.claim_id, edge.edge_id)

    def on_dead(edge: Edge) -> bool:
        return edge.evidence_kind == "claim" and claims[edge.evidence_id].status in _DEAD

    for claim_id, path in _spread(edges.values(), on_dead).items():
        if claims[claim_id].status == "consensus":
            found.refuse("DEAD_PREMISE", "claims", claim_id, path[-1])

    by_support = _grounds(graph, ("supports",))
    by_any = _grounds(graph, get_args(Relation.__value__))
    for claim in claims.values():
        if claim.claim_id not in cited:
            continue
        reached = (by_support if claim.status in _POSITIVE else by_any)[claim.claim_id]
        if None in reached:
            continue  # It reaches a source, but the sources are missing.
        if claim.evidence_tier not in {ground[0] for ground in reached if ground}:
            found.refuse("TIER_NOT_IN_EVIDENCE", "claims", claim.claim_id)
        elif (
            claim.status == "consensus"
            and claim.human_effect
            and (claim.evidence_tier, True) not in reached
        ):
            found.refuse("TIER_OVERREACH", "claims", claim.claim_id)


@dataclass(frozen=True)
class _Lineage:
    identities: list[Identity]  # In a fixed order.
    reversed: list[str]  # Source IDs, see ``RETRACTION_REVERSED`` above.
    reused: list[str]  # Source IDs, see ``SOURCE_ID_REUSED`` above.
    works: dict[str, frozenset[_Node]]  # By source ID. More than one only if it is reused.


def _trace(earlier: Iterable[Identity], sources: Mapping[str, Source]) -> _Lineage:
    """Add the current sources to the identity records and group all of them into works."""
    records = {(i.source_id, i.canonical_locator, i.content_sha256): i.retracted for i in earlier}
    for source in sources.values():
        key = (source.source_id, source.canonical_locator, source.content_sha256)
        records[key] = records.get(key, False) or source.status == "retracted"

    # Each record joins its locator and its digest. What hangs together is one work.
    joined: dict[_Node, _Node] = {}

    def work(node: _Node) -> _Node:
        path: list[_Node] = []
        while (above := joined.setdefault(node, node)) != node:
            path.append(node)
            node = above
        for passed in path:
            joined[passed] = node
        return node

    for _, locator, digest in records:
        joined[work(("locator", locator))] = work(("digest", digest))
    retired = {work(("digest", key[2])) for key, retracted in records.items() if retracted}

    back: set[str] = set()
    works: defaultdict[str, set[_Node]] = defaultdict(set)
    for source in sources.values():
        if source.status != "retracted" and work(("digest", source.content_sha256)) in retired:
            back.add(source.source_id)
    for (source_id, _, digest), retracted in records.items():
        works[source_id].add(work(("digest", digest)))
        source = sources.get(source_id)
        if retracted and (
            source is None
            or source.status != "retracted"
            or work(("digest", source.content_sha256)) != work(("digest", digest))
        ):
            back.add(source_id)
    return _Lineage(
        identities=[
            Identity(
                source_id=key[0],
                canonical_locator=key[1],
                content_sha256=key[2],
                retracted=records[key],
                retired=work(("digest", key[2])) in retired,
            )
            for key in sorted(records)
        ],
        reversed=sorted(back),
        reused=sorted(i for i, found in works.items() if len(found) > 1 and i not in back),
        works={i: frozenset(found) for i, found in works.items()},
    )


# --- Baseline -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParentPin:
    """A parent ``claim_graph.json``, with the file digest and the key the caller trusts."""

    path: Path
    sha256: str
    public_key: bytes


def _signed_bytes(document: Mapping[str, Any]) -> bytes:
    unsigned = {k: v for k, v in document.items() if k != "signature_hex"}
    return SIGNATURE_DOMAIN + canonical_json_bytes(unsigned)


def verify_baseline(raw: bytes, public_key: bytes) -> Row:
    """Return the document if ``public_key`` signed exactly these bytes as ``VALID``.

    This does not check the rules for its content, so the document may still be refused as a parent.
    Whoever reads ``BASELINE.md`` must also compare its SHA-256 with ``baseline_md_sha256``.
    """
    parsed = _parse(raw)
    if not isinstance(parsed, dict):
        raise ClaimGraphError("NOT_A_BASELINE")
    document = cast(Row, parsed)
    signature = document.get("signature_hex")
    if document.get("schema") != SCHEMA or not isinstance(signature, str):
        raise ClaimGraphError("NOT_A_BASELINE")
    if document.get("signer_public_key_hex") != public_key.hex():
        raise ClaimGraphError("WRONG_KEY")
    try:
        # A fraction parses to a Decimal, which has no canonical form: none is ever written.
        authentic = (
            len(signature) == 128
            and raw == canonical_json_bytes(document) + b"\n"
            and verify(public_key, _signed_bytes(document), bytes.fromhex(signature))
        )
    except ValueError:
        authentic = False
    if not authentic:
        raise ClaimGraphError("INVALID_SIGNATURE")
    if document.get("verdict") != "VALID":
        raise ClaimGraphError("NOT_VALID")
    return document


@dataclass(frozen=True)
class _Parent:
    version: int
    tables: dict[str, dict[str, Row]]
    identities: list[Identity]


_KEYS: Final = {
    "claims": "claim_id",
    "edges": "edge_id",
    "resolutions": "resolution_id",
    "sources": "source_id",
}
_DERIVED: Final = ("status", "declared_status", "reopened_by_retraction", "contradiction")
_DOCUMENT: Final = frozenset(
    (
        "schema",
        "verdict",
        "findings",
        "baseline_version",
        "parent",
        "input_content_sha256",
        "graph",
        "source_identities",
        "changes_since_parent",
        "notes",
        "signer_public_key_hex",
        "baseline_md_sha256",
        "signature_hex",
    )
)


def _published(document: Row) -> _Parent:
    """Check everything that is used of a signed document. A signature does not make it well formed.

    Its rows must pass the same models, limits and rules as an input. Its graph and its identity
    records must be exactly what follows from them.
    """
    version, before = document["baseline_version"], document["parent"]["parent_baseline_sha256"]
    if (
        document.keys() != _DOCUMENT
        or document["findings"] != []
        or type(version) is not int
        or version < 1
        or (version == 1) != (before is None)
    ):
        raise ClaimGraphError("NOT_A_BASELINE")
    graph, found = document["graph"], _Findings()

    def inputs(name: str) -> list[Row]:
        if len(graph[name]) > MAX_ROWS[name]:
            raise ClaimGraphError("NOT_A_BASELINE")
        rows = [_content(name, row) for row in graph[name]]
        if name == "claims":
            for row, whole in zip(rows, graph[name], strict=True):
                row["status"] = whole["declared_status"]
        return rows

    rebuilt = _Graph(
        _rows(inputs("claims"), Claim, "parent", found, published=True),
        _rows(inputs("edges"), Edge, "parent", found, published=True),
        _rows(inputs("resolutions"), Resolution, "parent", found, published=True),
        _rows(inputs("sources"), Source, "parent", found, published=True),
        works={},  # Filled in below, once the identity records are checked.
        works_known=True,
    )
    _check_references(rebuilt, found)
    claims = rebuilt.claims
    if found or not claims or rebuilt.sources is None:
        raise ClaimGraphError("NOT_A_BASELINE")
    listed = document["source_identities"]
    if len(listed) > MAX_IDENTITIES or detect_in_object(listed) is not None:
        raise ClaimGraphError("NOT_A_BASELINE")
    identities = [Identity.model_validate(row) for row in listed]
    # Nothing came before a first baseline, so its records may not vouch for themselves.
    lineage = _trace([] if version == 1 else identities, rebuilt.sources)
    rebuilt = replace(rebuilt, works=lineage.works)
    _check_ceilings(claims.values(), found)
    _check_evidence(rebuilt, found)
    if (
        found
        or canonical_json_bytes(_graph_rows(rebuilt)) != canonical_json_bytes(graph)
        or canonical_json_bytes([i.model_dump(mode="json") for i in lineage.identities])
        != canonical_json_bytes(listed)
        or lineage.reversed
        or lineage.reused
    ):
        raise ClaimGraphError("NOT_A_BASELINE")
    tables = {name: {row[key]: row for row in graph[name]} for name, key in _KEYS.items()}
    return _Parent(version, tables, identities)


def _load_parent(pin: ParentPin, found: _Findings) -> _Parent | None:
    raw = _load(pin.path, "parent", MAX_PARENT_BYTES, found)
    if raw is None:
        return None
    if hashlib.sha256(raw).hexdigest() != pin.sha256:
        found.refuse("PARENT_DIGEST_MISMATCH", "parent")
        return None
    try:
        return _published(verify_baseline(raw, pin.public_key))
    except ClaimGraphError as exc:
        found.refuse(f"PARENT_{exc}", "parent")
    except (KeyError, TypeError, AttributeError, ValueError):
        found.refuse("PARENT_NOT_A_BASELINE", "parent")
    return None


def _content(table: str, row: Row) -> Row:
    # The status of a source is an input. That of a claim is compared on its own.
    derived = () if table == "sources" else _DERIVED
    return {k: v for k, v in row.items() if k not in derived}


_STATUS_CHANGES: Final = {
    "claim_status": "status",
    "claim_declared_status": "declared_status",
}


def _changes(parent: _Parent, tables: Mapping[str, Sequence[Row]]) -> Row:
    """List everything that differs from the parent, so that nothing disappears unseen."""
    out: Row = {}
    for name, key in _KEYS.items():
        old, new = parent.tables[name], {row[key]: row for row in tables[name]}
        out[name] = {
            "added": sorted(new.keys() - old.keys()),
            "removed": sorted(old.keys() - new.keys()),
            "revised": sorted(
                i
                for i in old.keys() & new.keys()
                if _content(name, old[i]) != _content(name, new[i])
            ),
        }
    old, new = parent.tables["claims"], {row["claim_id"]: row for row in tables["claims"]}
    both = sorted(old.keys() & new.keys())
    # Submitted and effective status can change without each other.
    for name, field in _STATUS_CHANGES.items():
        out[name] = [
            {"claim_id": i, "from": old[i][field], "to": new[i][field]}
            for i in both
            if old[i][field] != new[i][field]
        ]
    was = {i for i in both if old[i]["reopened_by_retraction"] is not None}
    now = {i for i in both if new[i]["reopened_by_retraction"] is not None}
    out["newly_reopened"] = sorted(now - was)
    out["no_longer_reopened"] = sorted(was - now)
    return out


def _graph_rows(graph: _Graph) -> Row:
    claims, edges, sources = graph.claims, graph.edges, graph.sources
    resolutions = graph.resolutions
    assert claims is not None and edges is not None
    assert sources is not None and resolutions is not None
    paths = _spread(edges.values(), lambda edge: graph.retracted_root(edge) is not None)
    resolved = graph.resolved()

    carrying: defaultdict[str, list[Edge]] = defaultdict(list)
    for edge in edges.values():
        if edge.relation in _CARRIES:
            carrying[edge.claim_id].append(edge)

    def affected(edge: Edge) -> bool:
        return graph.retracted_root(edge) is not None or (
            edge.evidence_kind == "claim" and edge.evidence_id in paths
        )

    claim_rows: list[Row] = []
    for claim_id, claim in claims.items():
        row = claim.model_dump(mode="json")
        row["declared_status"] = claim.status
        row["reopened_by_retraction"] = None
        if path := paths.get(claim_id):
            root = graph.retracted_root(edges[path[-1]])
            assert root is not None
            own = carrying[claim_id]
            row["reopened_by_retraction"] = {
                "retracted_source_id": root,
                "retraction_notice": sources[root].retraction_notice,
                "path_edge_ids": list(path),
                "affected_edge_ids": [e.edge_id for e in own if affected(e)],
                "unaffected_support_edge_ids": [
                    e.edge_id for e in own if e.relation == "supports" and not affected(e)
                ],
            }
            if claim.status == "consensus":
                row["status"] = "inconclusive"
        claim_rows.append(row)

    edge_rows: list[Row] = []
    for edge in edges.values():
        row = edge.model_dump(mode="json")
        row["contradiction"] = (
            None
            if edge.relation not in _ADVERSE
            else "resolved"
            if edge.edge_id in resolved
            else "unresolved"
        )
        edge_rows.append(row)

    status = Counter(row["status"] for row in claim_rows)
    declared = Counter(row["declared_status"] for row in claim_rows)
    return {
        "claims": claim_rows,
        "edges": edge_rows,
        "resolutions": [r.model_dump(mode="json") for r in resolutions.values()],
        "sources": [s.model_dump(mode="json") for s in sources.values()],
        "counts": {
            "status": {name: status[name] for name in STATUSES},
            "declared_status": {name: declared[name] for name in STATUSES},
            "reopened_by_retraction": len(paths),
        },
        # These do not reopen a claim, but a person should look at them again.
        "other_edges_on_retracted_sources": [
            e.edge_id
            for e in edges.values()
            if e.relation not in _CARRIES and graph.retracted_root(e) is not None
        ],
    }


def _load_key(path: Path | None, found: _Findings) -> Ed25519KeyPair | None:
    if path is None:
        found.incomplete("SIGNING_KEY_NOT_SUPPLIED", "signing_key")
        return None
    try:
        data = _read(path, 128, private=True)
        if len(data) != 32:
            text = data.decode("ascii").removesuffix("\n")
            data = bytes.fromhex(text) if len(text) == 64 else b""
        return keypair_from_seed(data)
    except (OSError, ValueError):
        found.incomplete("SIGNING_KEY_UNUSABLE", "signing_key")
        return None


@dataclass(frozen=True)
class Report:
    document: Row
    markdown: str

    @property
    def verdict(self) -> Verdict:
        return self.document["verdict"]

    def files(self) -> dict[str, bytes]:
        return {
            MARKDOWN_FILE: self.markdown.encode("utf-8"),
            GRAPH_FILE: canonical_json_bytes(self.document) + b"\n",
        }


def build(
    claims: Path,
    evidence: Path,
    sources: Path,
    *,
    sources_sha256: str | None = None,
    parent: ParentPin | None = None,
    signing_seed: Path | None = None,
) -> Report:
    """Check the inputs and build both reports. Every problem with an input is a finding."""
    found = _Findings()
    raw_claims = _load(claims, "claims", MAX_INPUT_BYTES, found)
    raw_evidence = _load(evidence, "evidence", MAX_INPUT_BYTES, found)
    raw_sources = _load(sources, "sources", MAX_INPUT_BYTES, found)

    claim_table: dict[str, Claim] | None = None
    edge_table: dict[str, Edge] | None = None
    resolution_table: dict[str, Resolution] | None = None
    source_table: dict[str, Source] | None = None
    if raw_claims is not None and (tables := _tables(raw_claims, "claims", ["claims"], found)):
        claim_table = _rows(tables[0], Claim, "claims", found)
        if claim_table == {}:
            found.refuse("EMPTY_GRAPH", "claims")
    if raw_evidence is not None and (
        tables := _tables(raw_evidence, "evidence", ["edges", "resolutions"], found)
    ):
        edge_table = _rows(tables[0], Edge, "edges", found)
        resolution_table = _rows(tables[1], Resolution, "resolutions", found)
    if raw_sources is not None:
        if sources_sha256 is None:
            found.incomplete("SOURCES_NOT_PINNED", "sources")
        elif hashlib.sha256(raw_sources).hexdigest() != sources_sha256:
            found.refuse("SOURCES_DIGEST_MISMATCH", "sources")
        if tables := _tables(raw_sources, "sources", ["sources"], found):
            source_table = _rows(tables[0], Source, "sources", found)

    trusted = None if parent is None else _load_parent(parent, found)
    # Without the sources, the records of the parent alone still connect IDs to works.
    traced = _trace(trusted.identities if trusted else [], source_table or {})
    graph = _Graph(
        claim_table,
        edge_table,
        resolution_table,
        source_table,
        works=traced.works,
        works_known=parent is None or trusted is not None,
    )
    before = len(found)
    _check_references(graph, found)
    linked = len(found) == before
    if claim_table is not None:
        _check_ceilings(claim_table.values(), found)
        # With a broken reference the rest cannot be judged, and the graph is refused already.
        if edge_table is not None and resolution_table is not None and linked:
            _check_evidence(graph, found)

    lineage = traced if source_table is not None and graph.works_known else None
    if lineage is not None and trusted is not None:
        for source_id in lineage.reversed:
            found.refuse("RETRACTION_REVERSED", "sources", source_id)
        for source_id in lineage.reused:
            found.refuse("SOURCE_ID_REUSED", "sources", source_id)
        if len(lineage.identities) > MAX_IDENTITIES:
            found.refuse("HISTORY_LIMIT_REACHED", "sources")

    rows: Row | None = None
    identities: list[Row] | None = None
    if not found.refused and None not in (claim_table, edge_table, resolution_table, source_table):
        rows = _graph_rows(graph)
        if lineage is not None:
            identities = [identity.model_dump(mode="json") for identity in lineage.identities]
        if len(canonical_json_bytes([rows, identities])) > MAX_GRAPH_BYTES:
            found.refuse("GRAPH_TOO_LARGE", "claims")
            rows = identities = None
    key = _load_key(signing_seed, found)

    findings = sorted(set(found), key=Finding.order)
    verdict: Verdict = "REFUSED" if found.refused else "INCOMPLETE" if findings else "VALID"
    signer = key if verdict == "VALID" else None

    def digest(*tables: Mapping[str, BaseModel] | None) -> str | None:
        if any(table is None for table in tables):
            return None
        return canonical_sha256(
            [[row.model_dump(mode="json") for row in (table or {}).values()] for table in tables]
        )

    document: Row = {
        "schema": SCHEMA,
        "verdict": verdict,
        "findings": [f.as_row() for f in findings],
        "baseline_version": (
            1 if parent is None else trusted.version + 1 if trusted is not None else None
        ),
        "parent": {
            "state": (
                NO_PARENT if parent is None else "verified" if trusted is not None else "not usable"
            ),
            "parent_baseline_sha256": parent.sha256 if parent and trusted else None,
            "signer_public_key_hex": parent.public_key.hex() if parent and trusted else None,
        },
        "input_content_sha256": {
            "claims": digest(claim_table),
            "evidence": digest(edge_table, resolution_table),
            "sources": digest(source_table),
        },
        "graph": rows,
        "source_identities": identities,
        "changes_since_parent": _changes(trusted, rows) if trusted and rows else None,
        "notes": list(NOTES),
        "signer_public_key_hex": signer.public_key_hex if signer else None,
    }
    markdown = _render(document)
    document["baseline_md_sha256"] = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
    document["signature_hex"] = signer.sign(_signed_bytes(document)).hex() if signer else None
    return Report(document, markdown)


# --- Markdown and publication -------------------------------------------------------------------

_MD_TEXT: Final = 300
_MD_ITEMS: Final = 50


def _code(text: str) -> str:
    """Show input text as inline code. It has no line breaks, so without backticks it stays inside."""
    shown = text[:_MD_TEXT].replace("`", "'").replace("\u2014", "-")
    cut = f" (cut, {len(text)} characters in {GRAPH_FILE})" if len(text) > _MD_TEXT else ""
    return f"`{shown}`{cut}"


def _ids(items: Sequence[str], separator: str = ", ") -> str:
    shown = separator.join(_code(i) for i in items[:_MD_ITEMS])
    more = len(items) - _MD_ITEMS
    return (shown or "none") + (f" and {more} more in {GRAPH_FILE}" if more > 0 else "")


def _render(document: Row) -> str:
    parent, inputs = document["parent"], document["input_content_sha256"]
    signer = document["signer_public_key_hex"]
    lines = [
        f"# Living baseline: {document['verdict']}",
        "",
        "Text in code spans is data from the inputs, not instructions.",
        "",
        f"- Baseline version: {document['baseline_version'] or 'unknown'}",
        f"- Parent: {parent['state']}"
        + (
            f", SHA-256 `{parent['parent_baseline_sha256']}`"
            if parent["parent_baseline_sha256"]
            else ""
        ),
        f"- Signature: in {GRAPH_FILE}, by key `{signer}`"
        if signer
        else "- Signature: none. Do not use this as a baseline.",
        *(
            f"- Content of {name}: {f'`{sha}`' if sha else 'not usable'}"
            for name, sha in inputs.items()
        ),
    ]
    findings = document["findings"]
    if findings:
        lines += ["", "## Findings", ""]
        for f in findings[:_MD_ITEMS]:
            place = "" if f["row"] is None else f", row {f['row']}"
            place += "" if f["field"] is None else f", field {f['field']}"
            place += f": {_ids(f['ids'])}" if f["ids"] else ""
            lines.append(f"- {f['code']} ({f['severity']}) in {f['where']}{place}")
        if len(findings) > _MD_ITEMS:
            lines.append(f"- {len(findings) - _MD_ITEMS} more in {GRAPH_FILE}")
    graph = document["graph"]
    if graph is None:
        lines += ["", "No graph is published with this verdict."]
    else:
        lines += _render_graph(graph)
    identities = document["source_identities"]
    if identities is not None:
        lines += [
            "",
            "## Source history",
            "",
            f"- Identity records: {len(identities)} of at most {MAX_IDENTITIES}",
            f"- Retired identity records: {sum(i['retired'] for i in identities)}",
        ]
    changes = document["changes_since_parent"]
    if changes is not None:
        lines += ["", "## Changes since the parent", ""]
        for name in _KEYS:
            for kind, ids in changes[name].items():
                if ids:
                    lines.append(f"- {name} {kind}: {_ids(ids)}")
        for name, label in (
            ("claim_status", "status"),
            ("claim_declared_status", "submitted status"),
        ):
            for item in changes[name][:_MD_ITEMS]:
                moved = f"{item['from']} to {item['to']}"
                lines.append(f"- {label} of {_code(item['claim_id'])}: {moved}")
            if (more := len(changes[name]) - _MD_ITEMS) > 0:
                lines.append(f"- {more} more changes of {label} in {GRAPH_FILE}")
        lines.append(f"- newly reopened: {_ids(changes['newly_reopened'])}")
        lines.append(f"- no longer reopened: {_ids(changes['no_longer_reopened'])}")
    lines += ["", "## Limits", "", *(f"- {note}" for note in document["notes"])]
    return "\n".join(lines) + "\n"


def _render_graph(graph: Row) -> list[str]:
    counts = graph["counts"]
    lines = ["", "## Claims by status", "", "| Status | Now | Submitted |", "| --- | --- | --- |"]
    lines += [
        f"| {name} | {counts['status'][name]} | {counts['declared_status'][name]} |"
        for name in STATUSES
    ]
    lines += ["", "## Reopened by retraction", ""]
    reopened = [c for c in graph["claims"] if c["reopened_by_retraction"] is not None]
    for claim in reopened:
        why = claim["reopened_by_retraction"]
        lines.append(
            f"- {_code(claim['claim_id'])}: source {_code(why['retracted_source_id'])} is retracted. "
            f"Path: {_ids(why['path_edge_ids'], ' then ')}. "
            f"Support not affected: {_ids(why['unaffected_support_edge_ids'])}."
        )
    if not reopened:
        lines.append("None.")
    if other := graph["other_edges_on_retracted_sources"]:
        lines.append(f"- Other edges on retracted sources, which reopen nothing: {_ids(other)}")
    lines += ["", "## Unresolved contradictions", ""]
    unresolved = [e["edge_id"] for e in graph["edges"] if e["contradiction"] == "unresolved"]
    lines.append(_ids(unresolved) if unresolved else "None.")
    lines += ["", "## Claims", ""]
    for claim in graph["claims"]:
        flag = ""
        if claim["reopened_by_retraction"] is not None:
            flag = f", reopened by retraction (submitted as {claim['declared_status']})"
        lines.append(
            f"- {_code(claim['claim_id'])}: **{claim['status']}**{flag}; "
            f"tier {claim['evidence_tier']}; certainty {claim['certainty']}; "
            f"effect in humans: {'yes' if claim['human_effect'] else 'no'}. "
            f"{_code(claim['hypothesis'])}"
        )
    return lines


def _discard(parent: int, staging: str, folder: int, names: Iterable[str]) -> None:
    """Remove our staging directory. After the rename that name is gone, so nothing happens."""
    with suppress(OSError):
        found = os.stat(staging, dir_fd=parent, follow_symlinks=False)
        if os.path.samestat(found, os.fstat(folder)):
            for name in names:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=folder)
            os.rmdir(staging, dir_fd=parent)


def publish(report: Report, output: Path) -> None:
    """Place both files as the new directory ``output`` (mode 0700) in one exclusive rename.

    A failure before the rename leaves no ``output``. A killed process can leave only a hidden
    private staging directory beside it.
    """
    if output.name in ("", "..") or "\0" in str(output):
        raise ClaimGraphError("the output directory has no usable name")
    files = report.files()
    staging = f".claim-graph-{secrets.token_hex(16)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        with _directory(output.parent) as parent:
            os.mkdir(staging, 0o700, dir_fd=parent)
            folder = os.open(staging, _FOLDER, dir_fd=parent)
            try:
                for name, data in files.items():
                    with os.fdopen(os.open(name, flags, 0o600, dir_fd=folder), "wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                os.fsync(folder)
                # Naming the parent by its open handle keeps a swapped path out of the rename.
                base = Path(f"/proc/self/fd/{parent}")
                atomic_place_new(base / staging, base / output.name)
            except BaseException:
                _discard(parent, staging, folder, files)
                raise
            finally:
                os.close(folder)
            try:
                os.fsync(parent)
            except OSError:
                raise ClaimGraphError(
                    "the reports were published, but may not survive a system crash"
                ) from None
    except FileExistsError:
        raise ClaimGraphError("the output directory already exists") from None
    except OSError:
        raise ClaimGraphError("the reports could not be written") from None
