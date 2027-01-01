"""Public exhibit bundles: a verification walkthrough, with its DVR replay when there is one.

Layout of a bundle::

    exhibit.json                 canonical swarmlab.exhibit.v1
    vocabulary.json              optional labels for hashed names, only with a replay
    dvr/runs/<run_id>/...        the unchanged summary_only DVR bundle, only with a replay
    receipts/<sha256>.json       canonical swarmlab.public_receipt.v1, only when signed
    manifest.json                size and SHA-256 of every other file

The dashboard layer may import only ``swarmlab.contracts``, so the caller passes the DVR reader
in. The module ``swarmlab.telemetry.flusher`` satisfies :class:`DvrCodec` as it is.

- ``dvr_manifest_sha256`` is the ``manifest_sha256`` that the DVR manifest declares. It binds
  every chunk and keyframe digest. Without it the bundle holds the receipt stages only, and
  sequence ranges, labels or a replay are refused.
- With it, every stage needs a sequence range whose ends are recorded events. The DVR format does
  not say which receipt belongs to a verdict, so a player must not have to guess.
- :data:`PUBLISHER_CHECK` needs the original signed Witness envelopes. They hold private node
  details, so they are checked here and never copied. A reader cannot repeat that check and has to
  trust the publisher for it. Every envelope must come from a sealed sandbox, all of them must
  cover the same source and command, and reruns on several nodes need as many Witness nodes.
- :data:`PINNED_CHECK` needs public receipts instead, which a reader can verify again. Each rerun
  needs a receipt of its own, from the node that the stage names. Envelopes are then optional, but
  they are checked in full when they are supplied.

What a pinned receipt proves: the holder of the pinned key signed that this patch passed in a
sealed sandbox, for this attempt, node alias, source, command and replay digest.

What it does not prove:

- That the key belongs to a Witness. The keyring is trusted configuration of the caller. It is
  never read from a bundle or written to one, so a reader must get the pinned key from somewhere
  other than the bundle. Within one exhibit each key maps to exactly one alias and vice versa.
  Rotate keys between exhibits. For high assurance, pin ``node_alias`` on every active key.
- That the run is recent. An exhibit is an archive, so neither ``issued_at`` nor the request nonce
  is checked for freshness. Nonces must be unique within an exhibit. Callers can require exact
  nonce coverage, a signed fact id, base SHA, command digest and a minimum distinct signer count.
  Callers must issue and consume fresh nonces themselves to prevent replay.
- Anything else in the exhibit. Titles, ``shows``, ``source_pin``, fact ids and stages other than
  reruns are statements of the publisher, and no signature covers the bundle as a whole. Someone
  can remove the receipts together with the claim, and what is left is a valid unsigned exhibit.
  A reader who expects a signed one must pass ``require_signed=True`` or a non-null binding.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections import Counter
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol, TypedDict, cast

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from swarmlab.contracts.mission_control import (
    MAX_EXHIBIT_BYTES,
    MAX_VOCABULARY_BYTES,
    ExhibitDocument,
    ExhibitSignatureCheck,
    LeakFinding,
    PublicLeakError,
    PublicVocabulary,
    canonical_mission_bytes,
    parse_exhibit_document,
    parse_public_vocabulary,
    scan_public_payload,
)
from swarmlab.contracts.models import (
    WitnessOutcome,
    verify_ed25519_signature,
    witness_envelope_signing_payload,
    witness_receipt_signing_payload,
)
from swarmlab.contracts.public_receipt import (
    MAX_PUBLIC_RECEIPT_BYTES,
    PinnedKeyring,
    PublicWitnessReceipt,
    canonical_public_receipt_bytes,
    verify_public_witness_receipt,
)
from swarmlab.contracts.witness_output import observe_verifier_output
from swarmlab.dashboard.bounded_io import open_directory, read_at
from swarmlab.dashboard.loss_curve import loads_strict
from swarmlab.dashboard.public_bundle import check_directory, seal
from swarmlab.dashboard.static_export import (
    StaticExportError,
    StaticExportLeakError,
    publish_new_directory,
)

__all__ = [
    "EXHIBIT_KIND",
    "PINNED_CHECK",
    "PUBLISHER_CHECK",
    "UNVERIFIED",
    "DvrCodec",
    "DvrSource",
    "PublicExhibitBundle",
    "WitnessEvidence",
    "build_public_exhibit",
    "check_witness_evidence",
    "export_public_exhibit",
    "load_public_exhibit",
]

EXHIBIT_KIND: Final = "swarmlab.public_exhibit"
EXHIBIT_FILE: Final = "exhibit.json"
VOCABULARY_FILE: Final = "vocabulary.json"
DVR_DIR: Final = "dvr"
DVR_MANIFEST: Final = "manifest.json"
RECEIPT_DIR: Final = "receipts"
# An exhibit has at most 64 stages, so it never needs more receipts than that.
MAX_RECEIPTS: Final = 64
SUMMARY_ONLY: Final = "summary_only"
_HEX64_RE: Final = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_HEX128_RE: Final = re.compile(r"^[0-9a-f]{128}$", re.ASCII)
# The path forms of the DVR schema. None of them allows a separator or dot segment in a name.
_RUN_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
_CHUNK_PATH_RE: Final = re.compile(r"chunks/[0-9]{6}-[0-9a-f]{64}\.ndjson\.gz", re.ASCII)
_KEYFRAME_PATH_RE: Final = re.compile(r"keyframes/[0-9]{6}-[0-9a-f]{64}\.json\.gz", re.ASCII)
_DIR_NOFOLLOW_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC

# An exhibit can make one of these three statements and no other. Only PINNED_CHECK says that the
# Witness key is pinned and that a reader can verify the signature, so it needs public receipts.
# PUBLISHER_CHECK rests on private envelopes, which a reader cannot see.
PINNED_CHECK: Final = ExhibitSignatureCheck(
    checked_by="publisher", key_pinned=True, browser_verifiable=True
)
PUBLISHER_CHECK: Final = ExhibitSignatureCheck(
    checked_by="publisher", key_pinned=False, browser_verifiable=False
)
UNVERIFIED: Final = ExhibitSignatureCheck(
    checked_by="unverified", key_pinned=False, browser_verifiable=False
)


class DvrCodec(Protocol):
    """The part of ``swarmlab.telemetry.flusher`` that a public exhibit needs."""

    def load_and_verify_bundle(self, bundle_dir: Path | str, run_id: str) -> Any: ...


@dataclass(frozen=True)
class DvrSource:
    """A DVR bundle at ``<directory>/runs/<run_id>/`` and the codec that verifies it."""

    codec: DvrCodec
    directory: Path
    run_id: str


@dataclass(frozen=True)
class WitnessEvidence:
    """One original ``/v1/verify`` reply, and what the caller asked the Witness to run.

    ``public_key_hex`` must come from the caller's own records, not from the envelope.
    """

    envelope: Mapping[str, object] = field(repr=False)
    public_key_hex: str
    command: str = field(repr=False)
    metric_key: str | None = None
    parse_mode: Literal["json_stdout", "exit_code"] | None = None
    hostile_set_sha256: str | None = None


@dataclass(frozen=True)
class PublicExhibitBundle:
    """Verified content of a bundle. ``files`` maps every path to its exact bytes."""

    exhibit: ExhibitDocument
    vocabulary: PublicVocabulary | None
    files: Mapping[str, bytes] = field(repr=False)

    @property
    def replay_publishable(self) -> bool:
        """Whether the full replay is included. If not, show the receipt stages only."""
        return self.exhibit.dvr_manifest_sha256 is not None


@contextmanager
def _unchained() -> Generator[None]:
    """Drop the exception behind a refusal. ``from None`` only hides it, and it can hold input."""
    try:
        yield
    except StaticExportError as exc:
        exc.__context__ = None
        raise


# Witness signature ---------------------------------------------------------


class _Wire(BaseModel):
    # Envelopes carry more than what is signed. The rest is ignored and never published.
    model_config = ConfigDict(strict=True, extra="ignore", hide_input_in_errors=True)


class _Runner(_Wire):
    run_id: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    network_mode: str
    rootfs_read_only: bool
    guest_uid: int
    network_interfaces: int
    firecracker_rc: int


class _Envelope(_Wire):
    node: str
    daemon_id: str
    environment_digest: str
    base_sha: str | None
    patch_sha256: str
    verify_cmd_sha256: str
    # The wire reply and the stored receipts name this part differently.
    runner: _Runner = Field(validation_alias=AliasChoices("runner", "runner_receipt"))
    security_acceptance: bool
    mirror_tree_sha256: str | None = None
    request_nonce: str
    signer_pubkey_hex: str
    signature_hex: str
    envelope_signature_hex: str
    problem_id: str | None = None
    signed_metric_value: float | None = None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@_unchained()
def check_witness_evidence(evidence: WitnessEvidence, patch_sha256: str) -> WitnessOutcome:
    """Verify both signatures of one envelope for ``patch_sha256`` and return its outcome.

    The signed run must have used a sealed sandbox. A valid signature can cover a failed run, so
    read the outcome. An error never repeats envelope content.
    """
    return _verify_evidence(evidence, patch_sha256)[1]


def _is_sealed(envelope: _Envelope) -> bool:
    run = envelope.runner
    return (
        envelope.security_acceptance
        and run.firecracker_rc == 0
        and run.network_mode == "none"
        and run.rootfs_read_only
        and run.guest_uid > 0
        and run.network_interfaces == 0
    )


def _verify_evidence(
    evidence: WitnessEvidence, patch_sha256: str
) -> tuple[_Envelope, WitnessOutcome]:
    try:
        envelope = _Envelope.model_validate(dict(evidence.envelope))
        run = envelope.runner
        if not (
            _HEX64_RE.fullmatch(evidence.public_key_hex)
            and _HEX64_RE.fullmatch(envelope.signer_pubkey_hex)
            and _HEX128_RE.fullmatch(envelope.signature_hex)
            and _HEX128_RE.fullmatch(envelope.envelope_signature_hex)
        ):
            raise ValueError("invalid hex encoding")
        key = bytes.fromhex(evidence.public_key_hex)
        bound = (
            hmac.compare_digest(envelope.signer_pubkey_hex, evidence.public_key_hex)
            and envelope.patch_sha256 == patch_sha256
            and envelope.verify_cmd_sha256 == _sha(evidence.command)
        )
        observed = observe_verifier_output(
            run.stdout,
            exit_code=run.exit_code,
            timed_out=run.timed_out,
            command=evidence.command,
            problem_id=envelope.problem_id,
            metric_key=evidence.metric_key,
            parse_mode=evidence.parse_mode,
            stderr=run.stderr,
            hostile_set_sha256=evidence.hostile_set_sha256,
            firecracker_rc=run.firecracker_rc,
        )
        # No parent nonce: the replay of a hostile mutant is not evidence for this patch.
        receipt_payload = witness_receipt_signing_payload(
            daemon_id=envelope.daemon_id,
            run_id=run.run_id,
            request_nonce=envelope.request_nonce,
            base_sha=envelope.base_sha,
            patch_sha256=envelope.patch_sha256,
            command_sha256=envelope.verify_cmd_sha256,
            environment_digest=envelope.environment_digest,
            stdout_sha256=_sha(run.stdout),
            stderr_sha256=_sha(run.stderr),
            security_acceptance=envelope.security_acceptance,
            witness_outcome=observed.outcome,
            problem_id=envelope.problem_id,
            metric_value=observed.metric_value,
            metrics=observed.metrics,
            timing_samples_s=observed.timing_samples_s,
            warmup_samples_s=observed.warmup_samples_s,
            hostile_set_sha256=evidence.hostile_set_sha256,
        )
        envelope_payload = witness_envelope_signing_payload(
            node=envelope.node,
            daemon_id=envelope.daemon_id,
            run_id=run.run_id,
            request_nonce=envelope.request_nonce,
            base_sha=envelope.base_sha,
            patch_sha256=envelope.patch_sha256,
            verify_cmd_sha256=envelope.verify_cmd_sha256,
            environment_digest=envelope.environment_digest,
            stdout_sha256=_sha(run.stdout),
            stderr_sha256=_sha(run.stderr),
            exit_code=run.exit_code,
            timed_out=run.timed_out,
            network_mode=run.network_mode,
            rootfs_read_only=run.rootfs_read_only,
            guest_uid=run.guest_uid,
            network_interfaces=run.network_interfaces,
            firecracker_rc=run.firecracker_rc,
            security_acceptance=envelope.security_acceptance,
            receipt_payload_sha256=hashlib.sha256(receipt_payload).hexdigest(),
            mirror_tree_sha256=envelope.mirror_tree_sha256,
            problem_id=envelope.problem_id,
            metric_value=envelope.signed_metric_value,
        )
        signed = verify_ed25519_signature(
            key, receipt_payload, bytes.fromhex(envelope.signature_hex)
        ) and verify_ed25519_signature(
            key, envelope_payload, bytes.fromhex(envelope.envelope_signature_hex)
        )
    except (ValueError, TypeError, RecursionError):
        raise StaticExportError("a Witness envelope is malformed") from None
    if not bound:
        raise StaticExportError("a Witness envelope is for another key, patch or command")
    if not signed:
        raise StaticExportError("a Witness envelope has no valid signature")
    if not _is_sealed(envelope):
        raise StaticExportError("a Witness envelope is not from a sealed sandbox")
    return envelope, observed.outcome


def _check_signature_claim(
    exhibit: ExhibitDocument,
    evidence: Sequence[WitnessEvidence],
    receipts: Sequence[PublicWitnessReceipt],
) -> None:
    if exhibit.signature_check == UNVERIFIED:
        if evidence:
            raise StaticExportError("the exhibit ignores its Witness envelopes")
        return
    if receipts and not evidence:
        return
    envelopes: list[_Envelope] = []
    for item in evidence:
        envelope, outcome = _verify_evidence(item, exhibit.patch_sha256)
        # The public exhibit has no field for a failed rerun, so it must not hide one.
        if outcome != "pass":
            raise StaticExportError("a Witness envelope reports a run that did not pass")
        envelopes.append(envelope)
    if len({envelope.request_nonce for envelope in envelopes}) != len(envelopes):
        raise StaticExportError("two Witness envelopes share one request nonce")
    # Every rerun is shown as checked, so each one needs an envelope of its own.
    reruns = [stage for stage in exhibit.stages if stage.kind == "rerun"]
    if len(envelopes) < max(1, len(reruns)):
        raise StaticExportError("a publisher check needs one Witness envelope for each rerun")
    # The public aliases cannot be compared with the private names, but their number can.
    aliases = {stage.node for stage in reruns if stage.node is not None}
    nodes = {envelope.node for envelope in envelopes if envelope.node}
    daemons = {
        (envelope.node, envelope.daemon_id)
        for envelope in envelopes
        if envelope.node and envelope.daemon_id
    }
    if len(nodes) < len(aliases) or len(daemons) < len(aliases):
        raise StaticExportError("the reruns name more nodes than the Witness envelopes")
    if not all(envelope.base_sha and envelope.verify_cmd_sha256 for envelope in envelopes) or (
        len({(envelope.base_sha, envelope.verify_cmd_sha256) for envelope in envelopes}) != 1
    ):
        raise StaticExportError("the Witness envelopes do not share one source and command")
    if any(
        (receipt.base_sha, receipt.verify_cmd_sha256)
        != (envelopes[0].base_sha, envelopes[0].verify_cmd_sha256)
        for receipt in receipts
    ):
        raise StaticExportError("the public receipts are for another source or command")


# Public receipts -----------------------------------------------------------


def _verify_receipt(
    item: PublicWitnessReceipt | bytes, exhibit: ExhibitDocument, keyring: PinnedKeyring
) -> tuple[bytes, PublicWitnessReceipt]:
    """Verify one receipt against the pins and the exhibit. Return its canonical bytes too."""
    try:
        raw = item if isinstance(item, bytes) else canonical_public_receipt_bytes(item)
        check = verify_public_witness_receipt(raw, keyring, require_pass=True, require_sealed=True)
        # The verifier has accepted these bytes but does not return the fields.
        receipt = PublicWitnessReceipt.model_validate_json(raw)
        canonical = canonical_public_receipt_bytes(receipt)
    except (ValueError, TypeError, RecursionError) as exc:
        # The contract raises plain ValueErrors with fixed texts. Any subclass can hold input.
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        raise StaticExportError(f"a public receipt does not verify: {reason}") from None
    if raw != canonical:
        raise StaticExportError("a public receipt is not canonical JSON")
    if check != exhibit.signature_check:
        raise StaticExportError("the exhibit does not claim the check of its public receipts")
    if (receipt.patch_sha256, receipt.attempt_public_id, receipt.dvr_manifest_sha256) != (
        exhibit.patch_sha256,
        exhibit.attempt_public_id,
        exhibit.dvr_manifest_sha256,
    ):
        raise StaticExportError("a public receipt is for another patch, attempt or replay")
    return raw, receipt


class _Bindings(TypedDict, total=False):
    expected_fact_id: str | None
    expected_base_sha: str | None
    expected_verify_cmd_sha256: str | None
    expected_request_nonces: Collection[str] | None
    min_distinct_signers: int | None


def _check_receipts(
    exhibit: ExhibitDocument,
    items: Sequence[PublicWitnessReceipt | bytes],
    keyring: PinnedKeyring | None,
    *,
    expected_fact_id: str | None = None,
    expected_base_sha: str | None = None,
    expected_verify_cmd_sha256: str | None = None,
    expected_request_nonces: Collection[str] | None = None,
    min_distinct_signers: int | None = None,
) -> tuple[dict[str, bytes], tuple[PublicWitnessReceipt, ...]]:
    """Verify all receipts of a signed exhibit and return their files and fields."""
    if not items:
        raise StaticExportError("a signed exhibit requires at least one public receipt")
    if keyring is None:
        raise StaticExportError("a public receipt needs a pinned keyring")
    if len(items) > MAX_RECEIPTS:
        raise StaticExportError("the exhibit has too many public receipts")
    verified = [_verify_receipt(item, exhibit, keyring) for item in items]
    receipts = tuple(receipt for _, receipt in verified)
    if len({receipt.request_nonce for receipt in receipts}) != len(receipts):
        raise StaticExportError("two public receipts share one request nonce")
    # Both sides use public aliases here, so each rerun is matched with a receipt of its node. A
    # rerun without a node takes any receipt that is left over.
    reruns = [stage.node for stage in exhibit.stages if stage.kind == "rerun"]
    named = Counter(node for node in reruns if node is not None)
    if len(receipts) < len(reruns) or named - Counter(r.node_alias for r in receipts):
        raise StaticExportError("each rerun needs a public receipt of its own from its node")
    pairs = {(r.key_id, r.node_alias) for r in receipts}
    signers = {r.key_id for r in receipts}
    if not len(signers) == len(pairs) == len({r.node_alias for r in receipts}):
        raise StaticExportError("public signer and alias bindings conflict")
    if min_distinct_signers is not None and (
        type(min_distinct_signers) is not int or not 1 <= min_distinct_signers <= len(signers)
    ):
        raise StaticExportError("distinct signer requirement not satisfied")
    if len({(r.fact_id, r.base_sha, r.verify_cmd_sha256) for r in receipts}) != 1:
        raise StaticExportError(
            "the public receipts do not share one source and command for one fact"
        )
    first = receipts[0]
    if (
        (expected_fact_id is not None and first.fact_id != expected_fact_id)
        or (expected_base_sha is not None and first.base_sha != expected_base_sha)
        or (
            expected_verify_cmd_sha256 is not None
            and first.verify_cmd_sha256 != expected_verify_cmd_sha256
        )
    ):
        raise StaticExportError("unexpected public receipt fact, source or command")
    if expected_request_nonces is not None:
        if isinstance(expected_request_nonces, (str, bytes, bytearray, Mapping)) or not isinstance(
            cast(object, expected_request_nonces), Collection
        ):
            raise StaticExportError("unexpected request nonce coverage")
        nonces = tuple(expected_request_nonces)
        if not all(type(n) is str for n in nonces) or Counter(nonces) != Counter(
            r.request_nonce for r in receipts
        ):
            raise StaticExportError("unexpected request nonce coverage")
    files = {f"{RECEIPT_DIR}/{hashlib.sha256(raw).hexdigest()}.json": raw for raw, _ in verified}
    return files, receipts


def _read_receipts(directory: int) -> tuple[bytes, ...]:
    """Read the receipt files of a bundle. Their names are compared later, with all others."""
    try:
        names = _list_nofollow(directory, (RECEIPT_DIR,))
    except FileNotFoundError:
        return ()
    if len(names) > MAX_RECEIPTS:
        raise StaticExportError("the exhibit has too many public receipts")
    return tuple(
        read_at(directory, (RECEIPT_DIR, name), MAX_PUBLIC_RECEIPT_BYTES) for name in sorted(names)
    )


# DVR replay ----------------------------------------------------------------


@dataclass(frozen=True)
class _Replay:
    files: dict[str, bytes]
    manifest_sha256: str
    seqs: frozenset[int]
    # Hashed names that may be labelled, as (field, id).
    names: frozenset[tuple[str, str]]


def _texts(value: object) -> Iterable[tuple[bool, str]]:
    """Every string below ``value``, with whether it is a key. The codec has bounded the depth."""
    if isinstance(value, str):
        yield False, value
    elif isinstance(value, dict):
        for key, child in cast(dict[str, object], value).items():
            yield True, key
            yield from _texts(child)
    elif isinstance(value, list):
        for child in cast(list[object], value):
            yield from _texts(child)


def _check_replay_text(documents: Iterable[object]) -> None:
    """Leak-check each distinct string once. A whole replay exceeds the gate's size limit."""
    seen: set[tuple[bool, str]] = set()
    for document in documents:
        for item in _texts(document):
            if item in seen:
                continue
            seen.add(item)
            is_key, text = item
            findings = scan_public_payload({text: None} if is_key else text)
            if findings:
                raise PublicLeakError([LeakFinding(f.rule, DVR_DIR) for f in findings])


def _references(entries: object, pattern: re.Pattern[str]) -> list[dict[str, Any]]:
    """Read one reference list of a DVR manifest. Every path must have its fixed safe form."""
    if not isinstance(entries, list):
        raise ValueError("expected an array")
    refs: list[dict[str, Any]] = []
    for entry in cast(list[object], entries):
        if not isinstance(entry, dict):
            raise ValueError("expected an object")
        ref = cast(dict[str, Any], entry)
        path = ref.get("path")
        if not isinstance(path, str) or not pattern.fullmatch(path):
            raise ValueError("unsafe artifact path")
        refs.append(ref)
    return refs


def _read_replay(source: DvrSource) -> _Replay:
    # The codec is injected, so its result is checked again before a path or byte is used.
    try:
        verified = source.codec.load_and_verify_bundle(source.directory, source.run_id)
        artifacts = dict(cast(Mapping[str, bytes], verified.artifacts))
        manifest = cast(dict[str, Any], loads_strict(artifacts[DVR_MANIFEST]))
        level, digest, run_id = (
            manifest[key] for key in ("detail_level", "manifest_sha256", "run_id")
        )
        # Never coerce: a number must not pass for the text that a caller expects.
        if not (isinstance(level, str) and isinstance(digest, str) and isinstance(run_id, str)):
            raise ValueError("expected a string")
        refs = [
            *_references(manifest["chunks"], _CHUNK_PATH_RE),
            *_references(manifest["keyframes"], _KEYFRAME_PATH_RE),
        ]
        paths = {ref["path"] for ref in refs}
        intact = (
            len(paths) == len(refs)
            and artifacts.keys() == {DVR_MANIFEST, *paths}
            and all(
                type(ref["bytes"]) is int
                and ref["bytes"] == len(artifacts[ref["path"]])
                and ref["sha256"] == hashlib.sha256(artifacts[ref["path"]]).hexdigest()
                for ref in refs
            )
        )
        events = [event.model_dump(mode="json") for event in verified.events]
        keyframes = [keyframe.model_dump(mode="json") for keyframe in verified.keyframes]
        if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
            raise ValueError("unsafe run_id")
        seqs = frozenset(int(event["seq"]) for event in events)
        names = frozenset(
            (name, str(event["payload"][name]))
            for event in events
            for name in ("problem_id", "name")
            if name in event["payload"]
        )
    except Exception:
        # The bundle is untrusted and the codec is injected, so any failure is a refusal.
        raise StaticExportError("the DVR bundle does not verify") from None
    if level != SUMMARY_ONLY:
        raise StaticExportError("only a summary_only DVR bundle may be published")
    if not intact or run_id != source.run_id:
        raise StaticExportError("the DVR bundle does not match its manifest")
    _check_replay_text([manifest, *events, *keyframes])
    prefix = f"{DVR_DIR}/runs/{run_id}"
    files = {f"{prefix}/{path}": data for path, data in artifacts.items()}
    return _Replay(files, digest, seqs, names)


def _check_replay_links(
    exhibit: ExhibitDocument, replay: _Replay, vocabulary: PublicVocabulary | None
) -> None:
    if exhibit.dvr_manifest_sha256 != replay.manifest_sha256:
        raise StaticExportError("the exhibit names another DVR bundle")
    for index, stage in enumerate(exhibit.stages):
        if stage.first_seq is None or stage.last_seq is None:
            raise StaticExportError(f"stages[{index}]: a replay needs a sequence range")
        if not {stage.first_seq, stage.last_seq} <= replay.seqs:
            raise StaticExportError(f"stages[{index}]: the range is not in the replay")
    for index, entry in enumerate(vocabulary.entries if vocabulary else ()):
        if (entry.field, entry.id) not in replay.names:
            raise StaticExportError(f"vocabulary entries[{index}]: unknown to the replay")


# Bundle --------------------------------------------------------------------


def _assemble(
    exhibit: ExhibitDocument,
    dvr: DvrSource | None,
    vocabulary: PublicVocabulary | None,
    receipts: Sequence[PublicWitnessReceipt | bytes],
    keyring: PinnedKeyring | None,
    require_signed: bool,
    bindings: _Bindings,
) -> tuple[PublicExhibitBundle, tuple[PublicWitnessReceipt, ...]]:
    """Check everything a reader can check, and return the exact files and verified receipts."""
    verified: tuple[PublicWitnessReceipt, ...] = ()
    try:
        # Parse the bytes that are published, whatever built the objects.
        files = {EXHIBIT_FILE: canonical_mission_bytes(exhibit)}
        exhibit = parse_exhibit_document(files[EXHIBIT_FILE])
        if vocabulary is not None:
            files[VOCABULARY_FILE] = canonical_mission_bytes(vocabulary)
            vocabulary = parse_public_vocabulary(files[VOCABULARY_FILE])
        if receipts or any(value is not None for value in bindings.values()):
            receipt_files, verified = _check_receipts(exhibit, receipts, keyring, **bindings)
            files.update(receipt_files)
        elif require_signed:
            raise StaticExportError("a signed exhibit is required, but there is no public receipt")
        elif exhibit.signature_check not in (PUBLISHER_CHECK, UNVERIFIED):
            raise StaticExportError("the exhibit claims a stronger signature check than exists")
        if exhibit.dvr_manifest_sha256 is None:
            if dvr is not None or vocabulary is not None:
                raise StaticExportError("a replay is blocked while dvr_manifest_sha256 is null")
            if any(s.first_seq is not None or s.last_seq is not None for s in exhibit.stages):
                raise StaticExportError("a sequence range needs a replay")
        elif dvr is None:
            raise StaticExportError("the exhibit names a DVR bundle that was not supplied")
        else:
            replay = _read_replay(dvr)
            _check_replay_links(exhibit, replay, vocabulary)
            files.update(replay.files)
    except PublicLeakError as exc:
        raise StaticExportLeakError(f"exhibit refused: {exc}") from None
    except ValueError as exc:
        # A parser error can hold the input, so it is neither repeated nor chained.
        raise StaticExportError(f"exhibit refused: {type(exc).__name__}") from None
    sealed = MappingProxyType(seal(EXHIBIT_KIND, files))
    return PublicExhibitBundle(exhibit, vocabulary, sealed), verified


@_unchained()
def build_public_exhibit(
    exhibit: ExhibitDocument,
    *,
    dvr: DvrSource | None = None,
    vocabulary: PublicVocabulary | None = None,
    evidence: Sequence[WitnessEvidence] = (),
    receipts: Sequence[PublicWitnessReceipt | bytes] = (),
    keyring: PinnedKeyring | None = None,
    require_signed: bool = False,
    expected_fact_id: str | None = None,
    expected_base_sha: str | None = None,
    expected_verify_cmd_sha256: str | None = None,
    expected_request_nonces: Collection[str] | None = None,
    min_distinct_signers: int | None = None,
) -> PublicExhibitBundle:
    """Verify an exhibit with everything it refers to. Nothing is written.

    ``receipts`` makes a signed exhibit. It needs ``keyring``, and an exhibit that states
    :data:`PINNED_CHECK`. ``require_signed`` refuses an exhibit without receipts.
    Any non-null binding requires signed receipts. Expected fact, base and command apply to
    all receipts; expected nonces must match exactly. Signer thresholds count distinct pins.
    Keys and aliases must pair one-to-one even for unnamed reruns. Rotate between exhibits,
    not within one. For high assurance, pin ``node_alias`` on every active key.
    Raises ``StaticExportError``, or ``StaticExportLeakError`` for private text.
    """
    bundle, verified = _assemble(
        exhibit,
        dvr,
        vocabulary,
        tuple(receipts),
        keyring,
        require_signed,
        _Bindings(
            expected_fact_id=expected_fact_id,
            expected_base_sha=expected_base_sha,
            expected_verify_cmd_sha256=expected_verify_cmd_sha256,
            expected_request_nonces=expected_request_nonces,
            min_distinct_signers=min_distinct_signers,
        ),
    )
    _check_signature_claim(bundle.exhibit, evidence, verified)
    return bundle


def export_public_exhibit(
    exhibit: ExhibitDocument,
    output_dir: Path,
    *,
    dvr: DvrSource | None = None,
    vocabulary: PublicVocabulary | None = None,
    evidence: Sequence[WitnessEvidence] = (),
    receipts: Sequence[PublicWitnessReceipt | bytes] = (),
    keyring: PinnedKeyring | None = None,
    require_signed: bool = False,
    expected_fact_id: str | None = None,
    expected_base_sha: str | None = None,
    expected_verify_cmd_sha256: str | None = None,
    expected_request_nonces: Collection[str] | None = None,
    min_distinct_signers: int | None = None,
) -> PublicExhibitBundle:
    """Build an exhibit and publish it to the new directory ``output_dir`` in one step.

    The arguments are those of :func:`build_public_exhibit`. The keyring is never written.
    """
    bundle = build_public_exhibit(
        exhibit,
        dvr=dvr,
        vocabulary=vocabulary,
        evidence=evidence,
        receipts=receipts,
        keyring=keyring,
        require_signed=require_signed,
        expected_fact_id=expected_fact_id,
        expected_base_sha=expected_base_sha,
        expected_verify_cmd_sha256=expected_verify_cmd_sha256,
        expected_request_nonces=expected_request_nonces,
        min_distinct_signers=min_distinct_signers,
    )
    publish_new_directory(bundle.files, output_dir)
    check_directory(output_dir, bundle.files)
    return bundle


def _list_nofollow(directory: int, parts: Sequence[str]) -> list[str]:
    """List the folder ``parts`` under an open directory fd without following any symlinks."""
    current = os.dup(directory)
    try:
        for part in parts:
            child = os.open(part, _DIR_NOFOLLOW_FLAGS, dir_fd=current)
            os.close(current)
            current = child
        return os.listdir(current)
    finally:
        os.close(current)


@_unchained()
def load_public_exhibit(
    root: Path,
    codec: DvrCodec,
    *,
    keyring: PinnedKeyring | None = None,
    require_signed: bool = False,
    expected_fact_id: str | None = None,
    expected_base_sha: str | None = None,
    expected_verify_cmd_sha256: str | None = None,
    expected_request_nonces: Collection[str] | None = None,
    min_distinct_signers: int | None = None,
) -> PublicExhibitBundle:
    """Verify a published bundle before playback and return the checked bytes.

    The directory must hold exactly the files, manifest included, that are rebuilt from its verified
    content. A receipt signs only its own statement, not the whole bundle. Play from ``files``, not
    from the directory.

    A bundle with receipts needs ``keyring``, which must not come from the bundle or its source.
    Without one it is refused and never treated as unsigned. An unsigned bundle still loads when a
    keyring is given, unless ``require_signed`` or a receipt binding is set.
    """
    try:
        with open_directory(root) as directory:
            exhibit_json = read_at(directory, (EXHIBIT_FILE,), MAX_EXHIBIT_BYTES)
            try:
                vocabulary_json = read_at(directory, (VOCABULARY_FILE,), MAX_VOCABULARY_BYTES)
            except FileNotFoundError:
                vocabulary_json = None
            exhibit = parse_exhibit_document(exhibit_json)
            vocabulary = (
                None if vocabulary_json is None else parse_public_vocabulary(vocabulary_json)
            )
            dvr = None
            if exhibit.dvr_manifest_sha256 is not None:
                runs = _list_nofollow(directory, (DVR_DIR, "runs"))
                if len(runs) != 1:
                    raise StaticExportError("the bundle must hold one DVR run")
                dvr = DvrSource(codec, root / DVR_DIR, runs[0])
            receipts = _read_receipts(directory)
    except PublicLeakError as exc:
        raise StaticExportLeakError(f"exhibit refused: {exc}") from None
    except (OSError, ValueError, RecursionError) as exc:
        raise StaticExportError(f"exhibit unreadable: {type(exc).__name__}") from None
    bundle, _ = _assemble(
        exhibit,
        dvr,
        vocabulary,
        receipts,
        keyring,
        require_signed,
        _Bindings(
            expected_fact_id=expected_fact_id,
            expected_base_sha=expected_base_sha,
            expected_verify_cmd_sha256=expected_verify_cmd_sha256,
            expected_request_nonces=expected_request_nonces,
            min_distinct_signers=min_distinct_signers,
        ),
    )
    check_directory(root, bundle.files)
    return bundle
