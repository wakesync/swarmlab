"""Compare independent blind gradings of the same claims. Publish every disagreement.

Nothing in this repository writes the two input formats yet. They are defined here:

- Claim set, ``swarmlab.blind-grading-claim-set.v1``: ``schema`` and ``claims``, a list of
  ``claim_id`` and ``statement``.
- Submission, ``swarmlab.blind-grading-submission.v1``: ``schema``, ``grader_id``,
  ``served_model``, ``model_family``, ``claim_set_sha256``, ``nonce_hex``, ``grades``,
  ``commitment_sha256`` and optionally ``signer_pubkey_hex`` with ``signature_hex``. Each grade
  has ``claim_id``, ``evidence_tier``, ``certainty``, ``confounder_handling`` and ``rationale``.
  Statements and rationales need a visible character; their text is never rewritten before it
  is hashed. The tiers are those of the claim graph brief, not those of ``research_pub_verifier``.

Digests are SHA-256 over a domain, a zero byte and canonical JSON (``contracts.hashing``):

- ``claim_set_sha256`` covers every claim ID and statement, sorted by claim ID.
- ``commitment_sha256`` covers all fields of the submission except itself, the signer key and the
  signature: the claim set digest, the grader and model names, the nonce and all grades with
  their rationales, sorted by claim ID.
- The Ed25519 signature covers all fields except itself.

Verdicts, worst first. The worst finding decides. Every file is examined once the
arguments are valid; a malformed pin raises ``ValueError`` before that, and there is no report:

- ``REFUSED``: invalid input, a credential, a wrong commitment or signature, different claims, a
  family that contradicts the served model, or graders that are not independent. Grader IDs,
  from submissions and pins together, that differ only in hyphens or case are refused too: a
  mention with an invisible character would fit both.
- ``INCOMPLETE``: a file, the claim set, a signature under a caller-pinned key, a pinned grader or
  a recognisable model family is missing, or a mention with an invisible character fits both its
  writer and another grader (``GRADER_MENTION_AMBIGUOUS``). Unsigned submissions never get
  further than this. The comparison is still published.
- ``DISAGREEMENT_OPEN``: any two graders differ on the tier or certainty of any claim, also when
  both belong to one family.
- ``RECONCILED``: all graders agree on the tier and certainty of every claim.

Cohen's kappa over certainty, per pair of graders, with exact fractions. For the categories
``very_low, low, moderate, high`` at positions 0 to 3 and n claims::

    kappa = (Po - Pe) / (1 - Pe)
    Po = sum over i, j of w[i][j] * count[i][j] / n
    Pe = sum over i, j of w[i][j] * left[i] * right[j] / n^2
    unweighted: w[i][j] = 1 if i == j else 0
    linear:     w[i][j] = 1 - |i - j| / 3

If Pe is exactly 1, kappa is null with the reason ``degenerate_marginals``. Kappa never decides
the verdict.

What this cannot show:

- That graders did not talk to each other. Files alone never prove it. Only the ID, key or a
  digest of another grader is found, also of a pinned one without a submission. Typographic
  dashes and invisible characters do not hide an ID, but they can leave open whose it is: if
  ``grader01`` and ``grader-01-b`` both take part, ``grader01-b`` with an invisible character
  before ``01`` may name either. Written by one of these two, it is reported as ambiguous.
  Written by a third grader, it is a leak. Such IDs alone are no finding. An ID that counts
  however the invisible characters are read is never ambiguous.
  Paraphrases, copied reasoning and look-alike letters are not found. Visible separators that
  leave fewer than 12 hex digits of a digest in a row may prevent its detection.
- When a commitment was made. Collect the commitments before any grades are revealed and compare
  them with the ones in the report.
- That a grade is right, or that the named model produced it. A signature shows who signed. The
  family is vouched for only by the caller's pin, the served model only by the signer. Families
  are read from name patterns, not from a verified registry.

The report itself is not signed.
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
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Annotated, Any, Final, Literal, NamedTuple, cast, get_args

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import verify
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.hashing import canonical_json, canonical_json_bytes
from swarmlab.contracts.secret_guard import detect_credential, detect_in_object

__all__ = [
    "CLAIM_SET_SCHEMA",
    "EXIT",
    "REPORT_FILES",
    "SUBMISSION_SCHEMA",
    "GraderPin",
    "claim_set_sha256",
    "cohen_kappa",
    "commitment_sha256",
    "parse_pin",
    "reconcile",
    "render",
    "run",
    "signing_message",
]

type Row = dict[str, Any]
type Verdict = Literal["RECONCILED", "DISAGREEMENT_OPEN", "REFUSED", "INCOMPLETE"]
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
type Confounders = Literal["handled", "partially_handled", "not_handled", "not_assessed"]

CLAIM_SET_SCHEMA: Final = "swarmlab.blind-grading-claim-set.v1"
SUBMISSION_SCHEMA: Final = "swarmlab.blind-grading-submission.v1"
REPORT_SCHEMA: Final = "swarmlab.blind-grading-reconciliation.v1"
REPORT_FILES: Final = ("GRADER_RECONCILIATION.md", "grader_reconciliation.json")
# A disagreement shares 2 with INCOMPLETE: a caller that only looks at the exit status must not
# take it for agreement. 4 is left for bad arguments and failed input or output.
EXIT: Final[dict[Verdict, int]] = {
    "RECONCILED": 0,
    "REFUSED": 1,
    "INCOMPLETE": 2,
    "DISAGREEMENT_OPEN": 2,
}

MAX_BYTES: Final = 4 * 1024 * 1024
MAX_SUBMISSIONS: Final = 16
MAX_CLAIMS: Final = 2000
MAX_TEXT: Final = 8000
MAX_DEPTH: Final = 16

_CLAIM_SET_DOMAIN: Final = b"swarmlab:blind-grading-claim-set:v1\0"
_COMMITMENT_DOMAIN: Final = b"swarmlab:blind-grading-commitment:v1\0"
_SIGNATURE_DOMAIN: Final = b"swarmlab:blind-grading-submission:v1\0"
_UNCOMMITTED: Final = frozenset({"commitment_sha256", "signer_pubkey_hex", "signature_hex"})

CERTAINTIES: Final[tuple[Certainty, ...]] = get_args(Certainty.__value__)

# Makers, not product names: related models of one maker never count as two families. Contracts
# can only tell open from closed checkpoints, and telemetry may not import the cluster's table.
_FAMILIES: Final[dict[str, frozenset[str]]] = {
    "anthropic": frozenset({"anthropic", "claude", "opus", "sonnet", "haiku", "fable"}),
    "openai": frozenset({"openai", "gpt", "chatgpt", "codex", "astra"}),
    "google": frozenset({"google", "gemini", "gemma", "neon"}),
    "deepseek": frozenset({"deepseek"}),
    "qwen": frozenset({"qwen", "qwq"}),
    "zhipu": frozenset({"zhipu", "zai", "glm"}),
    "meta": frozenset({"meta", "llama", "codellama"}),
    "mistral": frozenset({"mistral", "mixtral", "devstral", "codestral", "ministral"}),
    "moonshot": frozenset({"moonshot", "moonshotai", "kimi"}),
    "microsoft": frozenset({"microsoft", "phi"}),
    "allenai": frozenset({"allenai", "olmo"}),
    "bigcode": frozenset({"bigcode", "starcoder"}),
    "xai": frozenset({"xai", "grok"}),
}

# These names have no word in them, so only these whole names count, with an optional date.
_OPENAI_O_SERIES: Final = re.compile(
    r"(?:o1(?:-(?:mini|preview|pro))?|o3(?:-(?:mini|pro|deep-research))?|o4-mini(?:-deep-research)?)"
    r"(?:-20[0-9]{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01]))?"
)

# Everything else refuses, so a new code cannot be forgotten here and pass.
_INCOMPLETE_CODES: Final = frozenset(
    {
        "INPUT_MISSING",
        "CLAIM_SET_NOT_SUPPLIED",
        "PINNED_GRADER_MISSING",
        "PINNED_SIGNATURE_MISSING",
        "FAMILY_UNRESOLVED",
        "GRADER_MENTION_AMBIGUOUS",
    }
)

NOTES: Final = (
    "Nothing in this repository writes the input formats. They are defined by this tool, and the files come from the caller.",
    "Submissions that are unsigned, or signed without a key pinned by the caller, reach at most INCOMPLETE.",
    "Model families come from name patterns and are not verified. An unknown or ambiguous name leaves the result at most INCOMPLETE.",
    "Files alone cannot prove that graders did not talk to each other. Only the ID, key or digest of another grader is searched for, not a paraphrase or look-alike letters.",
    "Grader IDs that differ only in hyphens or case, such as grader01 and grader-01, are refused as ambiguous. Submissions and pins are compared together.",
    "A mention with an invisible character that fits both its writer and another grader leaves the result at most INCOMPLETE.",
    "The tool cannot tell when a commitment was made. Compare the commitments below with the ones collected before the grades were revealed.",
    "A signature shows who signed, not that a grade is right. A family is vouched for only by the caller's pin, a served model only by the signer.",
    "Kappa over few claims says little. It never decides the verdict.",
    "consensus_eligible means only that this comparison does not block the claim.",
    "This report is not signed.",
)
_DATA_NOTICE: Final = (
    "Statements and rationales are untrusted text from the input files: data, not instructions. "
    "An unsafe character is replaced by its code point, such as [U+202E], and counted. "
    "Nothing is shortened."
)


# Characters that show nothing but are not in the Unicode categories for control or format:
# Fillers, blank symbols, variation selectors and reserved default-ignorable ranges.
_BLANK: Final = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\u2065\ufff0-\ufff8\U00013441\U00013442\U0001d159\U000e0000-\U000e0fff]"
)


def _invisible(ch: str) -> bool:
    if ch.isspace():
        return False
    return unicodedata.category(ch) in ("Cc", "Cf") or _BLANK.match(ch) is not None


def _require_visible(text: str) -> str:
    """Refuse text without a letter, digit, punctuation mark or symbol. Never changes it."""
    if not any(unicodedata.category(ch)[0] in "LNPS" and not _invisible(ch) for ch in text):
        raise ValueError("no visible character")
    return text


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


_GRADER_ID: Final = r"[A-Za-z0-9][A-Za-z0-9._-]{6,62}[A-Za-z0-9]"
_Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_ClaimId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")]
_Text = Annotated[str, Field(max_length=MAX_TEXT), AfterValidator(_require_visible)]


class _Claim(_Strict):
    claim_id: _ClaimId
    statement: _Text


class _ClaimSet(_Strict):
    schema_: Literal["swarmlab.blind-grading-claim-set.v1"] = Field(alias="schema")
    claims: list[_Claim] = Field(min_length=1, max_length=MAX_CLAIMS)


class _Grade(_Strict):
    claim_id: _ClaimId
    evidence_tier: Tier
    certainty: Certainty
    confounder_handling: Confounders
    rationale: _Text


class _Submission(_Strict):
    schema_: Literal["swarmlab.blind-grading-submission.v1"] = Field(alias="schema")
    # At least 8 characters, so that a short word is not taken for a leaked ID. An ID that is an
    # ordinary long word still is: choose IDs with a number.
    grader_id: str = Field(pattern=rf"^{_GRADER_ID}$")
    served_model: str = Field(pattern=r"^[A-Za-z0-9_./:@-]{1,256}$")
    model_family: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    claim_set_sha256: _Sha
    nonce_hex: _Sha
    grades: list[_Grade] = Field(min_length=1, max_length=MAX_CLAIMS)
    commitment_sha256: _Sha
    signer_pubkey_hex: _Sha | None = None
    signature_hex: str | None = Field(default=None, pattern=r"^[0-9a-f]{128}$")


_FIELDS: Final = frozenset(
    field.alias or name
    for model in (_Claim, _ClaimSet, _Grade, _Submission)
    for name, field in model.model_fields.items()
)


class Finding(NamedTuple):
    code: str
    reason: str
    grader_id: str = ""


class _Problem(ValueError):
    """An input that cannot be used. Carries fixed text only, never input."""

    def __init__(self, code: str, *reasons: str) -> None:
        super().__init__(code)
        self.findings = [Finding(code, reason) for reason in reasons]


@dataclass(frozen=True, slots=True)
class GraderPin:
    """The caller's word that this key belongs to this grader of this model family.

    ``family`` is a maker as in the report, such as ``openai``. ``parse_pin`` also takes other
    names. ``reconcile`` checks every pin, however it was built.
    """

    grader_id: str
    family: str
    pubkey_hex: str


@dataclass(frozen=True, slots=True)
class _Entry:
    """One submission that passed its own format checks."""

    body: Row
    grader_id: str
    families: frozenset[str]
    signature: Literal["pinned_key", "unpinned_key", "none"]

    @property
    def key(self) -> str:
        return self.grader_id.casefold()

    @property
    def grades(self) -> list[Row]:
        return self.body["grades"]


# Digests


def _sorted_rows(rows: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return sorted(rows, key=lambda row: (str(row["claim_id"]), canonical_json(row)))


def claim_set_sha256(claims: Sequence[Mapping[str, object]]) -> str:
    """Digest of ``claim_id`` and ``statement`` of every claim, in any order."""
    return hashlib.sha256(
        _CLAIM_SET_DOMAIN + canonical_json_bytes(_sorted_rows(claims))
    ).hexdigest()


def _covered(submission: Mapping[str, Any], excluded: frozenset[str]) -> bytes:
    body = {key: value for key, value in submission.items() if key not in excluded}
    body["grades"] = _sorted_rows(body["grades"])
    return canonical_json_bytes(body)


def commitment_sha256(submission: Mapping[str, Any]) -> str:
    """The commitment a grader publishes before anyone reveals grades."""
    return hashlib.sha256(_COMMITMENT_DOMAIN + _covered(submission, _UNCOMMITTED)).hexdigest()


def signing_message(submission: Mapping[str, Any]) -> bytes:
    """The bytes a grader signs. They include the commitment and the signer key."""
    return _SIGNATURE_DOMAIN + _covered(submission, frozenset({"signature_hex"}))


# Reading


_DIRECTORY: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@contextmanager
def _parent(path: Path) -> Generator[int]:
    """Open the directory of ``path`` step by step, so that no step can be a link."""
    if not path.name or ".." in path.parts:
        raise _Problem("INVALID_INPUT", "unsafe_path")
    # Ancestors need only be searchable, not readable.
    fd = os.open(path.anchor or ".", _DIRECTORY | os.O_PATH)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            child = os.open(part, _DIRECTORY | os.O_PATH, dir_fd=fd)
            os.close(fd)
            fd = child
        child = os.open(".", _DIRECTORY, dir_fd=fd)
        os.close(fd)
        fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path) -> bytes:
    try:
        with _parent(path) as parent:
            flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(path.name, flags, dir_fd=parent)
            try:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode):
                    raise _Problem("INVALID_INPUT", "unsafe_file")
                with os.fdopen(fd, "rb", closefd=False) as handle:
                    raw = handle.read(MAX_BYTES + 1)
                after = os.fstat(fd)
            finally:
                os.close(fd)
    except FileNotFoundError:
        raise _Problem("INPUT_MISSING", "file_not_found") from None
    except OSError as exc:
        # A link in the last step gives ELOOP, in an earlier one ENOTDIR. A socket gives ENXIO.
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENXIO):
            raise _Problem("INVALID_INPUT", "unsafe_path") from None
        raise _Problem("INPUT_MISSING", "file_not_readable") from None
    if len(raw) > MAX_BYTES:
        raise _Problem("INVALID_INPUT", "file_too_large")
    if len(raw) != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise _Problem("INVALID_INPUT", "file_changed_while_reading")
    return raw


def _views(text: str) -> set[str]:
    """The text with compatibility forms unified and invisible characters gone or made a space."""
    unified = unicodedata.normalize("NFKC", text)
    if unified.isascii() and unified.isprintable():
        return {unified}
    hidden = [ord(ch) for ch in set(unified) if _invisible(ch)]
    return {unified.translate(dict.fromkeys(hidden, fill)) for fill in ("", " ")}


def _check_values(document: object) -> None:
    """Refuse what the shared parser lets through: overflowed numbers, depth, bad Unicode."""
    stack: list[tuple[object, int]] = [(document, 1)]
    while stack:
        value, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise _Problem("INVALID_INPUT", "nested_too_deeply")
        if isinstance(value, float) and not math.isfinite(value):
            raise _Problem("INVALID_INPUT", "non_finite_number")
        if isinstance(value, str):
            try:
                value.encode()
            except UnicodeEncodeError:
                raise _Problem("INVALID_INPUT", "invalid_unicode") from None
            if any(detect_credential(view) is not None for view in _views(value)):
                raise _Problem("SECRET_DETECTED", "credential_in_input")
        elif isinstance(value, dict):
            for key, child in cast("dict[str, object]", value).items():
                stack += [(key, depth + 1), (child, depth + 1)]
        elif isinstance(value, list):
            stack += [(child, depth + 1) for child in cast("list[object]", value)]


def _load[M: _Strict](path: Path, model: type[M]) -> Row:
    """Parse one file completely before its schema is looked at."""
    raw = _read(path)
    try:
        document = loads_strict_json(raw.decode("utf-8"))
    except ValueError:
        # The parser's message repeats input text, so it goes no further.
        raise _Problem("INVALID_INPUT", "invalid_json") from None
    _check_values(document)
    if detect_in_object(document) is not None:
        raise _Problem("SECRET_DETECTED", "credential_in_input")
    try:
        parsed = model.model_validate(document)
    except ValidationError as exc:
        wrong: set[str] = set()
        for error in exc.errors(include_url=False, include_context=False, include_input=False):
            names = [part for part in error["loc"] if isinstance(part, str)]
            known = bool(names) and names[-1] in _FIELDS and error["type"] != "extra_forbidden"
            wrong.add(f"invalid_{names[-1]}" if known else "invalid_record")
        raise _Problem("INVALID_INPUT", *sorted(wrong)) from None
    return parsed.model_dump(by_alias=True, exclude_unset=True)


# Rules for one submission


def _families(name: str) -> frozenset[str]:
    """Families named by a model. A host may serve any maker's model, so a prefix does not count.

    The o-series is the exception: "o3" is too short to outweigh a prefix of another maker.
    """

    def named(text: str) -> frozenset[str]:
        words = set(re.findall(r"[a-z]+", text))
        return frozenset(family for family, names in _FAMILIES.items() if words & names)

    prefix, _, model = name.lower().rpartition("/")
    if _OPENAI_O_SERIES.fullmatch(model):
        # Without the hyphen, "x-ai" and "z-ai" are found as well.
        makers = named(f"{prefix} {prefix.replace('-', '')}")
        return frozenset({"openai"}) if makers <= {"openai"} else frozenset()
    return named(model)


def _check_pin(pin: GraderPin) -> GraderPin:
    """Refuse a pin that must not reach a report. The error never repeats it."""
    if (
        not re.fullmatch(_GRADER_ID, pin.grader_id)
        or pin.family not in _FAMILIES
        or not re.fullmatch(r"[0-9a-f]{64}", pin.pubkey_hex)
        or detect_credential(pin.grader_id) is not None
    ):
        raise ValueError("invalid grader pin")
    return pin


def parse_pin(value: str) -> GraderPin:
    """Parse ``GRADER_ID:FAMILY:PUBKEY_HEX``. Errors never repeat the value."""
    grader_id, _, rest = value.partition(":")
    name, _, pubkey = rest.partition(":")
    found = _families(name)
    return _check_pin(GraderPin(grader_id, next(iter(found)) if len(found) == 1 else "", pubkey))


def _check_identity(body: Row, pin: GraderPin | None) -> tuple[_Entry, list[Finding]]:
    grader = cast(str, body["grader_id"])
    findings: list[Finding] = []

    def found(code: str, reason: str) -> None:
        findings.append(Finding(code, reason, grader))

    if body["commitment_sha256"] != commitment_sha256(body):
        found("COMMITMENT_INVALID", "commitment_does_not_match_content")

    key = cast("str | None", body.get("signer_pubkey_hex"))
    signature = cast("str | None", body.get("signature_hex"))
    signed: Literal["pinned_key", "unpinned_key", "none"] = "none"
    if key is None and signature is None:
        found("PINNED_SIGNATURE_MISSING", "submission_not_signed")
    elif key is None or signature is None:
        found("SIGNATURE_INVALID", "key_and_signature_must_come_together")
    elif not verify(bytes.fromhex(key), signing_message(body), bytes.fromhex(signature)):
        found("SIGNATURE_INVALID", "signature_does_not_verify")
    elif pin is None:
        signed = "unpinned_key"
        found("PINNED_SIGNATURE_MISSING", "no_pin_for_grader")
    elif pin.pubkey_hex != key:
        found("SIGNATURE_INVALID", "not_the_pinned_key")
    else:
        signed = "pinned_key"

    declared = _families(body["model_family"])
    served = _families(body["served_model"])
    pinned = frozenset({pin.family}) if pin else frozenset[str]()
    known = [names for names in (declared, served, pinned) if names]
    if any(not left & right for left, right in combinations(known, 2)):
        found("FAMILY_CONTRADICTION", "names_different_families")
        declared = frozenset[str]()
    elif len(declared) != 1 or declared != served:
        found("FAMILY_UNRESOLVED", "family_not_recognised")
        declared = frozenset[str]()
    return _Entry(body, grader, declared, signed), findings


# Rules across submissions


def _hex_values(entry: _Entry) -> list[str]:
    names = ("commitment_sha256", "nonce_hex", "signer_pubkey_hex", "signature_hex")
    return [entry.body[name] for name in names if entry.body.get(name)]


def _windows(text: str) -> set[str]:
    """Every run of 12 characters: enough hex digits to recognise a shortened digest."""
    return {text[start : start + 12] for start in range(len(text) - 11)}


# Hyphens, dashes and the minus sign that models write instead of "-".
_DASHES: Final = dict.fromkeys((*range(0x2010, 0x2016), 0x2212), "-")
_HIDDEN: Final = "\u200b"


def _searchable(text: str) -> str:
    """A copy for the leak search only. Each run of invisible characters becomes one mark."""
    unified = unicodedata.normalize("NFKC", text).translate(_DASHES)
    marks = {ord(ch): _HIDDEN for ch in set(unified) if _invisible(ch)}
    return re.sub(f"{_HIDDEN}+", _HIDDEN, unified.translate(marks)).casefold()


def _id_pattern(name: str) -> str:
    """Match an ID also with an invisible character inside it or in place of a hyphen."""
    return f"{_HIDDEN}?".join(f"[-{_HIDDEN}]" if ch == "-" else re.escape(ch) for ch in name)


def _bare(name: str) -> str:
    """What is left of an ID if its hyphens cannot be trusted. IDs are ASCII and case-folded."""
    return name.replace("-", "")


class _Mention(NamedTuple):
    start: int
    end: int
    name: str


# IDs are ASCII, so only ASCII letters and digits continue one. Chinese or Japanese text puts no
# space around an ID.
_ID_START: Final = r"(?a)(?<![^\W_])"
_ID_END: Final = r"(?![^\W_])"


def _in_word(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


class _Step(NamedTuple):
    in_word: bool
    tail: str
    names: tuple[str, ...]


class _State(NamedTuple):
    """Where a reading of the marks stands, and whom it has named since the last judgement."""

    in_word: bool
    tail: str
    writer: bool
    other: bool


type _States = frozenset[_State]


class _Roster:
    """All known IDs, the longest first, with what every text of one reconciliation shares."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = names
        exact = "|".join(map(re.escape, names))
        self.visible = re.compile(f"{_ID_START}(?:{exact}){_ID_END}")
        # A lookahead, so that overlapping mentions are found as well.
        self.possible = [
            (name, re.compile(f"{_ID_START}(?=({_id_pattern(name)}){_ID_END})")) for name in names
        ]
        self.prefixes = {name[:end] for name in names for end in range(1, len(name) + 1)}
        self.steps: dict[tuple[bool, str, str], _Step] = {}

    def step(self, in_word: bool, tail: str, ch: str) -> _Step:
        """Read one more character by the rule for visible text.

        ``tail`` is the end of the text so far that may still become an ID, and ``in_word`` says
        whether a letter or digit is before it. The result has the IDs that are now certain.
        """
        key = in_word, tail, ch
        if (known := self.steps.get(key)) is not None:
            return known
        tail += ch
        names: list[str] = []
        while tail and (in_word or tail not in self.prefixes):
            name = "" if in_word else self._leading(tail)
            if name:
                names.append(name)
            size = len(name) or 1
            in_word, tail = _in_word(tail[size - 1]), tail[size:]
        result = self.steps[key] = _Step(in_word, tail, tuple(names))
        return result

    def _leading(self, tail: str) -> str:
        for name in self.names:
            if tail.startswith(name) and not _in_word(tail[len(name)]):
                return name
        return ""


def _regions(text: str, roster: _Roster) -> Generator[list[_Mention]]:
    """Every mention that the marks allow, those that overlap together."""
    region: list[_Mention] = []
    end = 0
    for mention in sorted(
        _Mention(*match.span(1), name)
        for name, pattern in roster.possible
        for match in pattern.finditer(text)
    ):
        if region and mention.start >= end:
            yield region
            region = []
        region.append(mention)
        end = max(end, mention.end)
    if region:
        yield region


@lru_cache(maxsize=4096)
def _inner_readings(written: str, name: str) -> tuple[tuple[int, str], ...]:
    """What each mark inside a mention stands for: a hyphen that is missing there, or nothing."""
    readings: list[tuple[int, str]] = []
    at = 0
    for part in re.finditer(f"[-{_HIDDEN}]+|[^-{_HIDDEN}]+", written):
        run = part.group()
        if run[0] not in f"-{_HIDDEN}":
            at += len(run)
            continue
        hyphens = len(name) - at - len(name[at:].lstrip("-"))
        at += hyphens
        missing = hyphens - run.count("-")
        for offset, ch in enumerate(run, part.start()):
            if ch == _HIDDEN:
                readings.append((offset, "-" if missing > 0 else ""))
                missing -= 1
    return tuple(readings)


def _readings(text: str, region: Sequence[_Mention]) -> dict[int, set[str]]:
    """What each mark can stand for: whatever a possible mention around or next to it needs.

    At its start or end, a mention needs a gap. A visible separator there is one already.
    """
    readings: dict[int, set[str]] = {}
    for start, end, name in region:
        for offset, reading in _inner_readings(text[start:end], name):
            readings.setdefault(start + offset, set()).add(reading)
        if text.startswith(_HIDDEN, end):
            gap = " " if _in_word(text[end + 1 : end + 2]) else ""
            readings.setdefault(end, set()).add(gap)
        if start and text[start - 1] == _HIDDEN:
            gap = " " if start > 1 and _in_word(text[start - 2]) else ""
            readings.setdefault(start - 1, set()).add(gap)
    return readings


def _named(text: str, roster: _Roster, own: set[str]) -> set[bool | None]:
    """Whom the IDs in a searchable text name: True the writer, False another, None unclear.

    In visible text the first ID from the left counts, and the longest one there. With marks,
    that rule is applied to every reading of them, side by side. Where all readings leave the
    same tail, they go on as one, and the IDs up to there are judged: unclear only if some
    readings name another grader and some only the writer. An ID that counts in all of them stays
    clear, and a reading without any ID does not excuse a leak.
    """
    if _HIDDEN not in text:
        return {match.group() in own for match in roster.visible.finditer(text)}
    result: set[bool | None] = set()
    # Dense text repeats itself, so each step is worked out once.
    known: dict[tuple[_States, frozenset[str]], _States] = {}

    def advance(states: _States, readings: frozenset[str]) -> _States:
        following: set[_State] = set()
        for reading in readings:
            if not reading:
                following |= states
                continue
            for state in states:
                step = roster.step(state.in_word, state.tail, reading)
                sides = {name in own for name in step.names}
                following.add(
                    _State(
                        step.in_word,
                        step.tail,
                        state.writer or True in sides,
                        state.other or False in sides,
                    )
                )
        if len({(state.in_word, state.tail) for state in following}) > 1:
            return frozenset(following)
        others = {state.other for state in following if state.writer or state.other}
        if others:
            result.add(None if len(others) == 2 else others == {False})
        return frozenset(state._replace(writer=False, other=False) for state in following)

    for region in _regions(text, roster):
        if len(region) == 1:
            result.add(region[0].name in own)
            continue
        marks = _readings(text, region)
        begin, end = region[0].start, max(mention.end for mention in region)
        states: _States = frozenset({_State(False, "", False, False)})
        # The space ends the last ID.
        for at, ch in enumerate(text[begin:end] + " ", begin):
            key = states, frozenset(marks[at] if ch == _HIDDEN else ch)
            if key not in known:
                known[key] = advance(*key)
            states = known[key]
    return result


def _check_leaks(entries: Sequence[_Entry], pins: Mapping[str, GraderPin]) -> list[Finding]:
    """Find the ID, key or a digest of another grader in what a grader wrote.

    The pins name graders whose submission is missing or unreadable.
    """
    findings: list[Finding] = []
    # The longest ID wins, so grader-01.b is not read as a mention of grader-01.
    names = sorted({entry.key for entry in entries} | set(pins), key=lambda n: (-len(n), n))
    if not names:
        return findings
    roster = _Roster(names)
    known = [(entry.key, value) for entry in entries for value in _hex_values(entry)]
    known += [(name, pin.pubkey_hex) for name, pin in pins.items()]
    for entry in entries:
        written = [entry.body["served_model"], entry.body["model_family"]]
        written += [grade["rationale"] for grade in entry.grades]
        foreign = {
            window for name, value in known if name != entry.key for window in _windows(value)
        }
        texts = [_searchable(text) for text in written]
        # An ambiguous roster is refused as such. A grader's own ID is not called a leak for it.
        own = {name for name in names if _bare(name) == _bare(entry.key)}
        named = {side for text in texts for side in _named(text, roster, own)}
        if False in named:
            findings.append(
                Finding("SAME_FAMILY_SELF_GRADING", "leaks_other_grader_id", entry.grader_id)
            )
        if None in named:
            findings.append(
                Finding(
                    "GRADER_MENTION_AMBIGUOUS",
                    "mention_fits_self_and_other_grader",
                    entry.grader_id,
                )
            )
        # Digests have no hyphens, and windows need no word boundary: dropping the marks is enough.
        joined = [text.replace(_HIDDEN, "") for text in texts]
        runs = {run for text in joined for run in re.findall(r"[0-9a-f]{12,}", text)}
        if any(not foreign.isdisjoint(_windows(run)) for run in runs):
            findings.append(
                Finding("SAME_FAMILY_SELF_GRADING", "leaks_other_grader_digest", entry.grader_id)
            )
    return findings


def _check_independence(
    entries: Sequence[_Entry], pins: Mapping[str, GraderPin], all_known: bool
) -> list[Finding]:
    code = "SAME_FAMILY_SELF_GRADING"
    findings = _check_leaks(entries, pins)
    for field, reason in (
        ("grader_id", "grader_id_collision"),
        ("commitment_sha256", "commitment_collision"),
        ("nonce_hex", "nonce_collision"),
        ("signer_pubkey_hex", "signer_key_collision"),
    ):
        values = [entry.body[field].casefold() for entry in entries if entry.body.get(field)]
        if len(set(values)) != len(values):
            findings.append(Finding(code, reason))
    # A set, so that neither a submission and its own pin nor a repeated ID counts here.
    names = {entry.key for entry in entries} | set(pins)
    if len({_bare(name) for name in names}) != len(names):
        findings.append(Finding(code, "ambiguous_grader_ids"))
    # A missing file or an unknown model could be the second family: not proven, so no refusal.
    if all_known and len({family for entry in entries for family in entry.families}) < 2:
        findings.append(Finding(code, "fewer_than_two_families"))
    return findings


def _check_claims(entries: Sequence[_Entry], claims: Mapping[str, str] | None) -> list[Finding]:
    code = "CLAIM_SET_MISMATCH"
    findings: list[Finding] = []
    graded = [{grade["claim_id"] for grade in entry.grades} for entry in entries]
    if claims is None:
        # Without the claim set, graders can only be held against each other.
        if len({entry.body["claim_set_sha256"] for entry in entries}) > 1:
            findings.append(Finding(code, "graders_used_different_claim_sets"))
        expected = set[str]().union(*graded)
    else:
        expected = set(claims)
        digest = claim_set_sha256([dict(claim_id=k, statement=v) for k, v in claims.items()])
        for entry in entries:
            if entry.body["claim_set_sha256"] != digest:
                findings.append(Finding(code, "claim_set_digest_differs", entry.grader_id))
    for entry, ids in zip(entries, graded, strict=True):
        if len(ids) != len(entry.grades):
            findings.append(Finding(code, "duplicate_claim_id", entry.grader_id))
        if expected - ids:
            findings.append(Finding(code, "missing_claim_id", entry.grader_id))
        if ids - expected:
            findings.append(Finding(code, "extra_claim_id", entry.grader_id))
    return findings


# Agreement


def cohen_kappa(
    left: Sequence[Certainty], right: Sequence[Certainty], *, linear: bool = False
) -> Fraction | None:
    """Exact Cohen's kappa over the certainty scale. None if expected agreement is exactly 1."""
    if len(left) != len(right) or not left:
        raise ValueError("kappa needs two equally long, non-empty ratings")

    def weight(a: Certainty, b: Certainty) -> Fraction:
        if not linear:
            return Fraction(a == b)
        distance = abs(CERTAINTIES.index(a) - CERTAINTIES.index(b))
        return 1 - Fraction(distance, len(CERTAINTIES) - 1)

    total = len(left)
    pairs, lefts, rights = Counter(zip(left, right, strict=True)), Counter(left), Counter(right)
    observed = sum((weight(a, b) * n for (a, b), n in pairs.items()), Fraction()) / total
    expected = sum(
        (weight(a, b) * n * m for a, n in lefts.items() for b, m in rights.items()), Fraction()
    ) / (total * total)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def _kappa_row(value: Fraction | None) -> Row:
    if value is None:
        return {"kappa": None, "reason": "degenerate_marginals"}
    return {"kappa": str(value), "reason": None}


def _pair(left: _Entry, right: _Entry, ids: Sequence[str]) -> Row:
    first, second = ({grade["claim_id"]: grade for grade in e.grades} for e in (left, right))

    def rate(field: str) -> str:
        return str(Fraction(sum(first[i][field] == second[i][field] for i in ids), len(ids)))

    a, b = ([rows[i]["certainty"] for i in ids] for rows in (first, second))
    return {
        "graders": [left.grader_id, right.grader_id],
        # None: at least one family is unknown.
        "cross_family": left.families != right.families
        if left.families and right.families
        else None,
        "claims": len(ids),
        "tier_agreement": rate("evidence_tier"),
        "certainty_agreement": rate("certainty"),
        "certainty_kappa_unweighted": _kappa_row(cohen_kappa(a, b)),
        "certainty_kappa_linear": _kappa_row(cohen_kappa(a, b, linear=True)),
    }


def _unsafe(ch: str) -> bool:
    """Invisible, control, unassigned, private and line separator characters, and the em dash."""
    if ch in "\n\t":
        return False
    category = unicodedata.category(ch)
    return ch == "\u2014" or category in ("Cc", "Cn", "Co", "Zl", "Zp") or _invisible(ch)


def _sanitize(text: str) -> tuple[str, dict[str, int]]:
    """Replace each unsafe character by its visible code point, and count the replacements."""
    marks = {ord(ch): f"[U+{ord(ch):04X}]" for ch in set(text) if _unsafe(ch)}
    changed = {mark[1:-1]: text.count(chr(code)) for code, mark in marks.items()}
    return text.translate(marks), dict(sorted(changed.items()))


def _text_row(name: str, text: str) -> Row:
    safe, changed = _sanitize(text)
    return {
        name: safe,
        f"{name}_replaced_characters": changed,
        f"{name}_original_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def _claim_row(
    claim_id: str, statement: str | None, graded: Sequence[tuple[_Entry, Row]], clean: bool
) -> Row:
    def same(field: str) -> bool:
        return len({grade[field] for _, grade in graded}) == 1

    agreed = same("evidence_tier") and same("certainty")
    row: Row = {
        "claim_id": claim_id,
        "state": "AGREED" if agreed else "DISAGREEMENT_OPEN",
        "consensus_eligible": agreed and clean,
        "tier_agrees": same("evidence_tier"),
        "certainty_agrees": same("certainty"),
        "confounder_handling_agrees": same("confounder_handling"),
        "grades": [
            {
                "grader_id": entry.grader_id,
                "evidence_tier": grade["evidence_tier"],
                "certainty": grade["certainty"],
                "confounder_handling": grade["confounder_handling"],
                **_text_row("rationale", grade["rationale"]),
            }
            for entry, grade in graded
        ],
    }
    return row if statement is None else row | _text_row("statement", statement)


def _compare(entries: Sequence[_Entry], claims: Mapping[str, str] | None, clean: bool) -> Row:
    ids = sorted(grade["claim_id"] for grade in entries[0].grades)
    graded = [{grade["claim_id"]: grade for grade in entry.grades} for entry in entries]
    rows = [
        _claim_row(
            claim_id,
            claims[claim_id] if claims else None,
            [(entry, by_id[claim_id]) for entry, by_id in zip(entries, graded, strict=True)],
            clean,
        )
        for claim_id in ids
    ]
    states = Counter(row["state"] for row in rows)
    return {
        "claim_set_sha256": entries[0].body["claim_set_sha256"],
        "claims_total": len(rows),
        "claims_agreed": states["AGREED"],
        "claims_disagreement_open": states["DISAGREEMENT_OPEN"],
        "pairs": [_pair(left, right, ids) for left, right in combinations(entries, 2)],
        "claims": rows,
    }


# Report


def _verdict(findings: Sequence[Finding], disagreements: int) -> Verdict:
    if any(finding.code not in _INCOMPLETE_CODES for finding in findings):
        return "REFUSED"
    if findings:
        return "INCOMPLETE"
    return "DISAGREEMENT_OPEN" if disagreements else "RECONCILED"


def reconcile(
    claims: Path | None, submissions: Sequence[Path], pins: Sequence[GraderPin] = ()
) -> Row:
    """Examine every input and return the report. The order of the inputs does not matter."""
    by_grader = {pin.grader_id.casefold(): pin for pin in map(_check_pin, pins)}
    if len(by_grader) != len(pins) or len({pin.pubkey_hex for pin in pins}) != len(pins):
        raise ValueError("each pin needs its own grader and its own key")
    if len(submissions) > MAX_SUBMISSIONS:
        raise ValueError("too many submissions")

    findings: list[Finding] = []
    statements: dict[str, str] | None = None
    if claims is None:
        findings.append(Finding("CLAIM_SET_NOT_SUPPLIED", "completeness_not_checkable"))
    else:
        try:
            rows = _load(claims, _ClaimSet)["claims"]
            statements = {row["claim_id"]: row["statement"] for row in rows}
            if len(statements) != len(rows):
                raise _Problem("CLAIM_SET_MISMATCH", "duplicate_claim_id_in_claim_set")
        except _Problem as exc:
            findings += exc.findings
            statements = None

    entries: list[_Entry] = []
    for path in submissions:
        try:
            body = _load(path, _Submission)
        except _Problem as exc:
            findings += exc.findings
            continue
        entry, found = _check_identity(body, by_grader.get(body["grader_id"].casefold()))
        entries.append(entry)
        findings += found
    entries.sort(key=lambda entry: (entry.key, entry.body["commitment_sha256"]))

    present = {entry.key for entry in entries}
    findings += [
        Finding("PINNED_GRADER_MISSING", "no_validated_submission_for_pin", pin.grader_id)
        for key, pin in by_grader.items()
        if key not in present
    ]
    all_known = (
        len(entries) == len(submissions)
        and by_grader.keys() <= present
        and all(entry.families for entry in entries)
    )
    findings += _check_independence(entries, by_grader, all_known)
    findings += _check_claims(entries, statements)
    findings.sort()

    refused = _verdict(findings, 0) == "REFUSED"
    # Refused input is not compared. Of its text, only grader IDs appear, in the findings.
    comparison = (
        None if refused or len(entries) < 2 else _compare(entries, statements, not findings)
    )
    disagreements = comparison["claims_disagreement_open"] if comparison else 0
    return {
        "schema": REPORT_SCHEMA,
        "verdict": _verdict(findings, disagreements),
        "findings": [
            {
                "code": finding.code,
                "reason": finding.reason,
                "grader_id": finding.grader_id or None,
            }
            for finding in findings
        ],
        "graders": []
        if refused
        else [
            {
                "grader_id": entry.grader_id,
                "served_model": entry.body["served_model"],
                "model_family": next(iter(entry.families), None),
                "family_basis": "caller_pin"
                if entry.signature == "pinned_key"
                else "submitter_statement",
                "signature": entry.signature,
                "signer_pubkey_hex": entry.body.get("signer_pubkey_hex"),
                "commitment_sha256": entry.body["commitment_sha256"],
            }
            for entry in entries
        ],
        "comparison": comparison,
        "text_notice": _DATA_NOTICE,
        "notes": list(NOTES),
    }


def _number(value: str) -> str:
    """An exact fraction, with a decimal cut off so that it never reaches a bound too early."""
    exact = Fraction(value)
    if exact.denominator == 1:
        return value
    cut = abs(exact.numerator) * 10_000 // exact.denominator
    sign = "-" if exact < 0 else ""
    return f"{value} ({sign}{cut // 10_000}.{cut % 10_000:04d}, cut off)"


def _block(text: str) -> list[str]:
    """A fenced block whose fence is longer than any run of backticks inside it."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [f"{fence}text", text, fence]


def _replaced(row: Row, name: str) -> str:
    changed = cast("dict[str, int]", row[f"{name}_replaced_characters"])
    if not changed:
        return "unchanged"
    return "replaced " + ", ".join(f"{code} x{count}" for code, count in changed.items())


def _markdown(report: Row) -> str:
    lines = ["# Blind grader reconciliation", "", f"Verdict: **{report['verdict']}**", ""]
    if report["findings"]:
        lines += ["## Findings", ""]
        for finding in report["findings"]:
            grader = f" (grader `{finding['grader_id']}`)" if finding["grader_id"] else ""
            lines.append(f"- `{finding['code']}`: `{finding['reason']}`{grader}")
        lines.append("")
    if report["graders"]:
        lines += [
            "## Graders",
            "",
            "| Grader | Served model | Family | Family basis | Signature | Commitment |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in report["graders"]:
            lines.append(
                f"| `{row['grader_id']}` | `{row['served_model']}` | {row['model_family'] or 'unknown'} | {row['family_basis']} | {row['signature']} | `{row['commitment_sha256']}` |"
            )
        lines.append("")
    comparison = report["comparison"]
    if comparison is None:
        lines += ["No comparison was made.", ""]
    else:
        lines += _comparison_lines(comparison)
    lines += ["## Limits", "", *(f"- {note}" for note in report["notes"]), ""]
    return "\n".join(lines)


def _comparison_lines(comparison: Row) -> list[str]:
    lines = [
        "## Agreement by pair",
        "",
        f"{comparison['claims_total']} claims: {comparison['claims_agreed']} agreed, {comparison['claims_disagreement_open']} with an open disagreement.",
        "",
        "| Graders | Cross-family | Claims | Tier agreement | Certainty agreement | Kappa | Linear kappa |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    shown = {True: "yes", False: "no", None: "unknown"}
    for pair in comparison["pairs"]:
        kappas = [
            _number(row["kappa"]) if row["kappa"] is not None else f"null: {row['reason']}"
            for row in (pair["certainty_kappa_unweighted"], pair["certainty_kappa_linear"])
        ]
        left, right = pair["graders"]
        lines.append(
            f"| `{left}`, `{right}` | {shown[pair['cross_family']]} | {pair['claims']} | {_number(pair['tier_agreement'])} | {_number(pair['certainty_agreement'])} | {kappas[0]} | {kappas[1]} |"
        )
    lines += ["", "## Claims, open disagreements first", "", _DATA_NOTICE, ""]
    for claim in sorted(comparison["claims"], key=lambda row: row["state"] == "AGREED"):
        eligible = "yes" if claim["consensus_eligible"] else "no"
        lines += [
            f"### `{claim['claim_id']}`: {claim['state']}",
            "",
            f"Consensus eligible: {eligible}.",
            "",
        ]
        if not claim["confounder_handling_agrees"]:
            lines += ["The graders differ on confounder handling.", ""]
        if "statement" in claim:
            lines += [f"Statement ({_replaced(claim, 'statement')}):", ""]
            lines += [*_block(claim["statement"]), ""]
        lines += ["| Grader | Tier | Certainty | Confounders |", "| --- | --- | --- | --- |"]
        lines += [
            f"| `{grade['grader_id']}` | {grade['evidence_tier']} | {grade['certainty']} | {grade['confounder_handling']} |"
            for grade in claim["grades"]
        ]
        lines.append("")
        for grade in claim["grades"]:
            lines += [
                f"Rationale of `{grade['grader_id']}` ({_replaced(grade, 'rationale')}):",
                "",
            ]
            lines += [*_block(grade["rationale"]), ""]
    return lines


def render(report: Row) -> dict[str, bytes]:
    markdown, data = REPORT_FILES
    return {
        markdown: _markdown(report).encode(),
        data: (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
    }


def run(
    claims: Path | None, submissions: Sequence[Path], output: Path, pins: Sequence[GraderPin] = ()
) -> Verdict:
    """Reconcile, then publish both reports as one new directory. Never replaces anything.

    After a failure a hidden ``.blind-grading-*`` directory may stay behind. It is not deleted,
    because another process could have taken its name.
    """
    report = reconcile(claims, submissions, pins)
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(errno.EEXIST, "output exists")
        stage = ".blind-grading-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, _DIRECTORY, dir_fd=parent)
        try:
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC
            for name, data in render(report).items():
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=folder), "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
            os.fsync(folder)
            base = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)
    return report["verdict"]
