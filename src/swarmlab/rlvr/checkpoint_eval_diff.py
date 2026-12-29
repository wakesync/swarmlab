"""Offline checkpoint comparison, not a rerun of the four-arm Gym protocol.

Neither gym_eval (all arms together) nor eval_card (eight tasks) writes one
checkpoint. Supply two NEW JSON objects (8 MiB each), with these fields:

* format: "checkpoint-eval/v1". Digests are 64 lowercase hex characters.

* student (Gym student), checkpoint_sha256, synthetic (false), eval_seed (one
  shared unsigned 64-bit integer), heldout_manifest_sha256 (the sha256 inside heldout_manifest.json).
  That pin commits to every split row, contract and pack lock. The optional
  manifest file must match the bytes regenerated from the checked-out packs.
* grades: array of the core Gym grade fields, all 32 samples of every task,
  A/0 for base and one D/1..3 run for candidate. Grade seed is the training run,
  NOT the evaluation seed. Each record has manifest_sha256 (same ablation),
  arm, seed, task_id (pack:task), sample (0..31), passed (bool) and optionally
  receipt_id (digest or null). Do not project errored or synthetic runs.
* single_shot_replies: map each harness pack:task to its 32 assistant messages
  in sample order (the entire continuation is that one message). Prompts and
  contracts are implicit in the pin; tools and additional turns are forbidden.
  Include role, content (blank only on failure) and optionally reasoning_content
  (text or null). Each text is limited to 65,536 characters; the 8 MiB limit
  covers the entire file, so omit optional reasoning if necessary.
* signature_hex (optional): Ed25519 signature, 128 lowercase hex characters, over
  SIGNING_DOMAIN followed by the canonical JSON of the object without this field.

PROMOTE_CHECKPOINT requires both files to be signed by a key the caller pins with
--trusted-eval-key. With a pin, an unsigned or forged file is REFUSED. Without
one, an unsigned or unchecked comparison is at best HOLD.

Reply text is code: only token patterns are scanned, not assignments such as
``password = ...``. Reply text never reaches a report or error.

A valid signature shows only that a pinned key signed this JSON content. The
caller must check receipts and completeness independently. Neither signatures
nor digests establish what model, prompts, tools or seeds were actually used.
Errors disguised as false grades are undetectable.
"""

import errno
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import verify
from swarmlab.contracts.hashing import canonical_json_bytes
from swarmlab.contracts.open_weight import open_identity
from swarmlab.contracts.secret_guard import detect_credential, detect_in_object
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import heldout_eval_packs as h
from swarmlab.rlvr._bounded import loads_strict_json

LIMITS = (
    "Offline evaluation only. Never authorizes GPU spend or live rollout.",
    "PROMOTE_CHECKPOINT requires both checkpoint-eval/v1 files to carry an Ed25519 signature that verifies against a pinned --trusted-eval-key. Without a pinned key the verdict is at best HOLD.",
    "A signature shows that a pinned key signed the file, not that the grades are true. Independently check grades and Witness receipts. This report is unsigned.",
    "The held-out pin binds split assignments, contracts and pack locks, not authorship. We do not read weights, the ablation, or repo transcripts, or verify receipt signatures.",
    "Reply text is scanned for credential tokens, not assignments, and never reported.",
    "Cannot detect invented grades, errors recorded as failures, hidden tools, omitted turns, contamination, or false seed, model and prompt claims.",
)
METHOD = (
    "One pair per task at the shared evaluation seed. Counts pair equal sample indices; only task totals enter the test.",
    "Exact inclusive one-sided sign flip of candidate minus base pass counts. Under the null, task panels must be exchangeable independently across tasks.",
    "Tied totals do not vote. With d nonzero differences the minimum p is 1/2^d. None gives p=1; fewer than five cannot pass.",
    "Each split requires p <= 1/20 and a base pass rate of 5% to 60% inclusive.",
    "Both splits must pass separately. Overall is descriptive only.",
    "One prespecified comparison; no correction for repeated looks or candidate selection. This is not the four-arm Gym PASS gate.",
)
MAX_BYTES = 8 << 20
ALPHA = Fraction(1, 20)
SIGNING_DOMAIN = b"swarmlab:checkpoint-eval-grade:v1\x00"
UNVERIFIED = "unverified_eval_provenance"
BAD_SIGNATURE = "unsigned_or_forged_eval_signature"
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

type Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Panel = dict[tuple[str, int], bool]


class _Refusal(ValueError):
    """Fixed findings only. Never relay parser messages, which may quote the input."""


class UnsafeParent(ValueError):
    """The output parent cannot protect the staging directory."""


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Grade(_Strict):
    manifest_sha256: Digest
    arm: Literal["A", "D"]
    seed: int
    task_id: str = Field(max_length=256)
    sample: int = Field(ge=0, lt=g.SAMPLES)
    passed: bool
    receipt_id: Digest | None = None


class Reply(_Strict):
    role: Literal["assistant"]
    content: str = Field(max_length=65536)
    reasoning_content: str | None = Field(default=None, max_length=65536)


class Evaluation(_Strict):
    format: Literal["checkpoint-eval/v1"]
    student: str = Field(max_length=256)
    checkpoint_sha256: Digest
    synthetic: bool
    eval_seed: int = Field(ge=0, lt=2**64)
    heldout_manifest_sha256: Digest
    grades: list[Grade] = Field(min_length=24 * g.SAMPLES, max_length=24 * g.SAMPLES)
    single_shot_replies: dict[
        str, Annotated[list[Reply], Field(min_length=g.SAMPLES, max_length=g.SAMPLES)]
    ] = Field(min_length=12, max_length=12)
    signature_hex: Annotated[str, Field(pattern=r"^[0-9a-f]{128}$")] | None = None

    def panel(self, base: bool, splits: dict[str, list[str]], pin: str) -> Panel:
        if (
            not open_identity(self.student)
            or self.student != g.STUDENT
            or self.synthetic
            or self.heldout_manifest_sha256 != pin
            or self.checkpoint_sha256 in {"0" * 64, g.digest("")}
            or self.grades[0].manifest_sha256 in {"0" * 64, g.digest("")}
        ):
            raise _Refusal("invalid provenance")
        if self.single_shot_replies.keys() != set(splits[h.HARNESS]):
            raise _Refusal("invalid continuation")
        first = self.grades[0]
        if first.seed not in ((0,) if base else g.SEEDS):
            raise _Refusal("invalid run")
        expected = {(t, i) for tasks in splits.values() for t in tasks for i in range(g.SAMPLES)}
        panel: Panel = {}
        for row in self.grades:
            key = row.task_id, row.sample
            if (
                row.arm != ("A" if base else "D")
                or row.seed != first.seed
                or row.manifest_sha256 != first.manifest_sha256
                or key not in expected
            ):
                raise _Refusal("invalid grade")
            expected.remove(key)
            panel[key] = row.passed
        if expected:
            raise _Refusal("missing grades")
        for task, replies in self.single_shot_replies.items():
            for i, reply in enumerate(replies):
                if not reply.content.strip() and panel[task, i]:
                    raise _Refusal("blank reply graded as passed")
                for text in (reply.content, reply.reasoning_content):
                    if text and detect_credential(text, tokens_only=True):
                        raise _Refusal("credential")
        return panel


def signing_bytes(payload: g.Row) -> bytes:
    """Message signed for one grade file: every field except ``signature_hex``."""
    unsigned = {k: v for k, v in payload.items() if k != "signature_hex"}
    return SIGNING_DOMAIN + canonical_json_bytes(unsigned)


def _pinned_keys(keys: Sequence[str] | None) -> tuple[str, ...] | None:
    if keys is None:
        return None
    # A bare string is a sequence of characters, and an empty pin list trusts nobody.
    if (
        isinstance(keys, str)
        or not keys
        or any(type(k) is not str or not re.fullmatch(r"[0-9a-fA-F]{64}", k) for k in keys)
    ):
        raise ValueError("invalid trusted evaluation keys")
    return tuple(sorted({k.lower() for k in keys}))


def _signer(obj: object, keys: tuple[str, ...]) -> str:
    """Return the pinned key that signed the decoded file, or refuse it."""
    if isinstance(obj, dict):
        payload = cast(g.Row, obj)
        signature = payload.get("signature_hex")
        if isinstance(signature, str) and re.fullmatch(r"[0-9a-f]{128}", signature):
            message = signing_bytes(payload)
            for key in keys:
                if verify(bytes.fromhex(key), message, bytes.fromhex(signature)):
                    return key
    raise _Refusal(BAD_SIGNATURE)


@contextmanager
def _parent(path: Path) -> Generator[int]:
    if not path.name or ".." in path.parts:
        raise _Refusal("invalid path")
    fd = os.open("/" if path.is_absolute() else ".", _DIR)
    try:
        for part in path.parent.parts[int(path.is_absolute()) :]:
            child = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path) -> bytes:
    with _parent(path) as parent:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY, dir_fd=parent
        )
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
                raise _Refusal("not bounded regular input")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise _Refusal("oversized input")
            return data
        finally:
            os.close(fd)


def _counts(base: Panel, candidate: Panel, tasks: list[str]) -> g.Row:
    gains = losses = both = neither = 0
    deltas: list[int] = []
    for task in tasks:
        delta = 0
        for sample in range(g.SAMPLES):
            a, b = base[task, sample], candidate[task, sample]
            gains += b and not a
            losses += a and not b
            both += a and b
            neither += not a and not b
            delta += int(b) - int(a)
        deltas.append(delta)
    return dict(
        base_pass=both + losses,
        candidate_pass=both + gains,
        gain=gains,
        regression=losses,
        both_pass=both,
        both_fail=neither,
        net_gain=gains - losses,
        tasks_better=sum(x > 0 for x in deltas),
        tasks_worse=sum(x < 0 for x in deltas),
        tasks_tied=deltas.count(0),
        task_deltas=dict(zip(tasks, deltas, strict=True)),
    )


def _score(
    report: g.Row,
    base: Panel,
    candidate: Panel,
    splits: dict[str, list[str]],
    minimum: int,
    maximum: int | None,
) -> None:
    report["overall_descriptive"] = _counts(
        base, candidate, [t for tasks in splits.values() for t in tasks]
    )
    report["splits"] = {}
    for split, tasks in splits.items():
        result = _counts(base, candidate, tasks)
        deltas = [d for d in result["task_deltas"].values() if d]
        p = g.sign_flip(deltas)
        result.update(p=str(p), minimum_p=str(Fraction(1, 1 << len(deltas))))
        report["splits"][split] = result
        try:
            g.headroom(result["base_pass"] / (len(tasks) * g.SAMPLES))
        except ValueError:
            report["findings"].append(f"{split}: base headroom outside 5% to 60%")
        if p > ALPHA:
            report["findings"].append(f"{split}: insufficient evidence of improvement")
        if result["net_gain"] < minimum:
            report["findings"].append(f"{split}: below minimum net gain")
        if maximum is not None and result["tasks_worse"] > maximum:
            report["findings"].append(f"{split}: too many regressing tasks")
    report["verdict"] = "HOLD" if report["findings"] else "PROMOTE_CHECKPOINT"


def compare(
    base_eval: Path,
    candidate_eval: Path,
    *,
    manifest: Path | None = None,
    min_net_gain: int = 0,
    max_split_regressions: int | None = None,
    trusted_eval_keys: Sequence[str] | None = None,
) -> g.Row:
    """Judge both inputs before deciding. Missing files never mask known violations.

    Only files signed by one of ``trusted_eval_keys`` can earn PROMOTE_CHECKPOINT.
    """
    keys = _pinned_keys(trusted_eval_keys)
    if (
        type(min_net_gain) is not int
        or not 0 <= min_net_gain <= 12 * g.SAMPLES
        or (
            max_split_regressions is not None
            and (type(max_split_regressions) is not int or not 0 <= max_split_regressions <= 12)
        )
    ):
        raise ValueError("invalid policy")
    findings: list[str] = []
    signers: dict[str, str] = {}
    cap = "off" if max_split_regressions is None else str(max_split_regressions)
    report: g.Row = dict(
        policy=f"Per split: base pass rate 5% to 60% inclusive; p <= 1/20; minimum net gain in passed samples: {min_net_gain}; losing-task limit: {cap}.",
        verdict="REFUSED",
        findings=findings,
        limits=list(LIMITS),
        method=list(METHOD),
        min_net_gain=min_net_gain,
        max_split_regressions=max_split_regressions,
        inputs_sha256={},
        eval_provenance=dict(verified=False, trusted_eval_keys=list(keys or ()), signed_by=signers),
    )
    try:
        tasks = h.load_gym_tasks()
        files = h.render_bundle(tasks)
        pin = h.check_bundle(files, tasks)["sha256"]
    except h.RefusedError:
        findings.append("local pack validation failed")
        return report
    splits = {
        split: [t.problem_id for t in group] for split, group in h.assign_splits(tasks).items()
    }
    report["heldout_manifest_sha256"] = pin
    panels: dict[str, Panel] = {}
    runs: dict[str, Evaluation] = {}
    refused = False
    paths = {"base": base_eval, "candidate": candidate_eval}
    if manifest is not None:
        paths["manifest"] = manifest
    for role, path in paths.items():
        try:
            raw = _read(path)
            report["inputs_sha256"][role] = hashlib.sha256(raw).hexdigest()
            if role == "manifest":
                # Exact real writer bytes, not a comparison after float conversion.
                if raw != files[h.MANIFEST]:
                    raise _Refusal("wrong pin")
                continue
            obj = loads_strict_json(raw.decode())
            if keys is not None:
                signers[role] = _signer(obj, keys)
            run = Evaluation.model_validate(obj)
            panel = run.panel(role == "base", splits, pin)
            g.canonical(obj).encode()  # Reject lone surrogates.
            if detect_in_object(run.model_dump(exclude={"single_shot_replies"})):
                raise _Refusal("credential")
            runs[role] = run
            panels[role] = panel
        except FileNotFoundError:
            findings.append(f"{role}: missing")
        except OSError as exc:
            if exc.errno not in (errno.ENOTDIR, errno.ELOOP, errno.ENXIO, errno.ENODEV):
                raise
            refused = True
            findings.append(f"{role}: unsafe path")
        except _Refusal as exc:
            refused = True
            findings.append(f"{role}: {exc}")
        except (ValueError, RecursionError, OverflowError):
            refused = True
            findings.append(f"{role}: invalid evidence")
    if len(runs) == 2:
        a, b = runs["base"], runs["candidate"]
        if (
            a.eval_seed != b.eval_seed
            or a.grades[0].manifest_sha256 != b.grades[0].manifest_sha256
            or a.checkpoint_sha256 == b.checkpoint_sha256
        ):
            refused = True
            findings.append("incomparable seeds, ablations or checkpoint identities")
    if findings:
        report["verdict"] = "REFUSED" if refused else "INCOMPLETE"
        return report
    ids = [row.receipt_id for run in runs.values() for row in run.grades]
    report.update(
        distinct_receipt_ids=len(set(ids) - {None}),
        missing_receipt_ids=ids.count(None),
        eval_seed=runs["base"].eval_seed,
        manifest_sha256=runs["base"].grades[0].manifest_sha256,
        checkpoints={
            k: dict(sha256=v.checkpoint_sha256, arm=v.grades[0].arm, training_seed=v.grades[0].seed)
            for k, v in runs.items()
        },
    )
    report["eval_provenance"]["verified"] = signers.keys() == runs.keys()
    if not report["eval_provenance"]["verified"]:
        findings.append(UNVERIFIED)
    _score(report, panels["base"], panels["candidate"], splits, min_net_gain, max_split_regressions)
    return report


def markdown(report: g.Row) -> str:
    lines = [
        f"# Checkpoint diff: {report['verdict']}",
        "",
        *LIMITS,
        "",
        *METHOD,
        "",
        report["policy"],
        "",
        "Signed evaluation provenance: "
        + ("verified." if report["eval_provenance"]["verified"] else "NOT verified."),
        "",
        *report["findings"],
    ]
    if "checkpoints" in report:
        lines.extend(
            [
                "",
                f"Evaluation seed: {report['eval_seed']}",
                f"Receipt IDs across both runs: {report['distinct_receipt_ids']} distinct, {report['missing_receipt_ids']} missing.",
                *(
                    f"- {role} checkpoint: `{run['sha256']}`"
                    for role, run in report["checkpoints"].items()
                ),
            ]
        )
    for scope in (*h.SPLIT_FILES, "overall_descriptive"):
        if "splits" not in report:
            break
        row = report["splits"][scope] if scope in h.SPLIT_FILES else report[scope]
        lines.extend(
            ["", f"## {scope}", *(f"- {k}: {v}" for k, v in row.items() if k != "task_deltas")]
        )
        if scope in h.SPLIT_FILES:
            # Task names come only from the checked-out, lock-pinned packs.
            deltas: dict[str, int] = row["task_deltas"]
            delta, task = min((change, name) for name, change in deltas.items())
            loss = f"{-delta} of 32 samples on `{task}`" if delta < 0 else "none"
            lines.append(f"- Largest single-task loss: {loss}")
    return "\n".join(lines) + "\n"


def publish(report: g.Row, output: Path) -> None:
    """Linux: pin the parent fd. Leave failed stages private rather than unlink by name."""
    with _parent(output) as parent:
        info = os.fstat(parent)
        if info.st_uid not in (0, os.geteuid()) or (
            info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX
        ):
            raise UnsafeParent
        root = Path(f"/proc/self/fd/{parent}")
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError
        stage = ".checkpoint-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, _DIR, dir_fd=parent)
        try:
            for name, text in (
                ("diff.json", json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"),
                ("diff.md", markdown(report)),
            ):
                fd = os.open(
                    name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder
                )
                with os.fdopen(fd, "wb") as stream:
                    stream.write(text.encode())
                    stream.flush()
                    os.fsync(fd)
            os.fsync(folder)
            if not os.path.samestat(
                os.fstat(folder), os.stat(stage, dir_fd=parent, follow_symlinks=False)
            ):
                raise ValueError("stage replaced")
            atomic_place_new(root / stage, root / output.name)
            with suppress(OSError):
                os.fsync(parent)
        finally:
            os.close(folder)
