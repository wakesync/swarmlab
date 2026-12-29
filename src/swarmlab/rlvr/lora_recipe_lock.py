"""Check the four-arm Loop 2 LoRA experiment offline and lock what was checked.

``READY_FOR_GPU_GO`` means that every check here passed. It never authorizes spending,
and nothing here starts a GPU, a trainer or a network call.

What the evidence is:

- **Recipe**: one JSON object per arm, format ``swarmlab.loop2_lora_recipe.v1`` (``Recipe``
  below). An operator writes it by hand; no code in this repository emits it. The arms must
  match each other and the plan that ``scripts/train_gym_lora.py`` computes for the same data.
- **Ablation**: the ``build_ablation`` directory. This is what the trainer reads.
- **Export**: the ``export_gym_sft`` directory. Its shards hold only ``messages``, so rights,
  task IDs and Witness fields come from the ablation rows. The exporter is run again on those
  rows without publishing, and every shard must have the digest that run produces. The trainer
  does not read these shards.
- **Registry**: the output of ``scripts/run_loop2_gym_sweep.py --dry-run-plan
  --include-held-out`` with ``--pack`` for every pack of the sweep. It must equal the ``Task``
  set that the caller derives from the pack files, and the row checks use that derived set,
  never the submitted one. Any pack that the sweep does not cover is refused.

Every value in the lock describes the whole supplied input, or is null because it could not be
computed, or has a name that says otherwise: ``pack_*`` comes from the task packs, and
``min_count`` and ``first_examples`` may be partial.

What the checks cannot show:

- The trainer hard-codes its recipe and does not read the lock. Before launch, compare the
  fields that its ``--dry-run-plan`` output shares with ``training_plan``, and both source
  digests. Do not wait for ``plan.json``: a live run writes it and starts training at once.
- ``trainer_sha256`` and ``gym_chat_sha256`` bind the trainer script and shared encoding
  module, not the tokenizer assets. Pass the sweep directory's tokenizer digest and the
  local tokenizer directory to the trainer to bind those separately.
- Token counts are declared in the rows. Only a live run retokenizes them.
- The checkout is trusted: the trainer, the task packs and the code here come from it.
- ``base_model_sha256`` must match across arms, but the trainer loads weights by name and
  nothing here hashes them.
- Prompt digests find exact copies only: a whole system, user or assistant text, or a whole
  reasoning text. Edited or embedded copies need the near-duplicate checker,
  ``scripts/check_gym_decontamination.py``.
- ``provider_model_verified`` and the Witness fields are claims in the rows. Arm D's final
  answer must be the patch its row binds, but receipt digests are checked only for form and
  reuse, not against receipts or signatures, and the reasoning is bound to nothing. Use
  ``build-ablation --receipts`` with trusted receipts to match them.
- Pack locks, backends, the router and the Witness service are the job of
  ``scripts/check_loop2_readiness.py``, which does not read training rows or shards.
"""

import hashlib
import json
import math
import os
import re
import secrets
import stat
import sys
import unicodedata
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swarmlab.rlvr import distill as d
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr.sft_export import export_gym_sft

Row = dict[str, Any]

LOCK_KIND = "swarmlab.loop2_lora_lock.v1"
READY = "READY_FOR_GPU_GO"
NO_GO = "NO_GO"
# Requested arm names to the letters that gym_eval and the trainer use.
ARMS = {
    "A_base": "A",
    "B_openfrontier": "B",
    "C_unverified_matched": "C",
    "D_swarmlab_verified": "D",
}
TRAINED = ("B", "C", "D")
# The trainer builds no scheduler and exports no constant for it. A test inspects its source.
TRAINER_SCHEDULER = "constant"
QUARANTINE = frozenset(
    {"closed_model_non_gym", "unverified_quarantined", "closed_frontier_quarantined"}
)
NOTES = (
    "Only READY_FOR_GPU_GO means that the checks passed. No verdict authorizes spending.",
    "min_count is a lower bound: an unreadable row stops its remaining checks, and a null training_plan or matches_source means that the comparison was not made.",
    "The trainer does not read this lock or the exported shards. Before launch, compare the fields its --dry-run-plan output shares with training_plan, and both source digests with trainer_sha256 and gym_chat_sha256. Pin the tokenizer separately with the sweep digest. A live run starts training as soon as it has written plan.json.",
    "Token counts are declared in the rows until the trainer retokenizes them in a live run.",
    "base_model_sha256 is the operator's claim. No weights were hashed.",
    "Prompt digests find exact copies only. Run the near-duplicate checker for edited copies.",
    "Router and Witness fields are claims in the rows. No receipt or signature was checked here.",
)

MAX_DOC_BYTES = 4 << 20
MAX_JSONL_BYTES = 64 << 20
MAX_ROWS = 50_000
MAX_INT_DIGITS = 18
MAX_EXAMPLES = 20
_SHA = re.compile(r"[0-9a-f]{64}")
# How export_gym_sft joins reasoning and answer in think_tags mode.
_THINK = re.compile(r"<think>\n(.*)\n</think>\n\n(.*)", re.DOTALL)
_MALFORMED = (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError)

type Code = Literal[
    "ARM_MISMATCH",
    "TRAINER_MISMATCH",
    "CONTAMINATION_DETECTED",
    "REGISTRY_MISMATCH",
    "UNREGISTERED_TASK",
    "RIGHTS_VIOLATION",
    "PROVENANCE_VIOLATION",
    "ABLATION_REFUSED",
    "SHARD_MISMATCH",
]


class Refused(ValueError):
    """Unusable input. Messages hold fixed text, known file names and row numbers only."""


class MissingEvidence(Refused):
    """Required evidence is absent or empty."""


class PublishUncertain(Exception):
    """The lock is in place, but a later step failed, so it may not survive a crash."""


# ---------------------------------------------------------------------------
# Untrusted files
# ---------------------------------------------------------------------------


def _absolute(path: Path, label: str) -> Path:
    """Refuse ``..``: removing it as text would skip the symlink check of the part before it."""
    if ".." in path.parts:
        raise Refused(f"{label}: parent traversal")
    return Path.cwd() / path


def _open_dir(path: Path, label: str) -> int:
    """Open a directory one component at a time, following no symlink."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parts = _absolute(path, label).parts[1:]
    fd = os.open("/", flags)
    for part in parts:
        try:
            child = os.open(part, flags, dir_fd=fd)
        except FileNotFoundError:
            raise MissingEvidence(f"{label}: missing") from None
        except OSError:
            raise Refused(f"{label}: symlink, non-directory or unreadable path") from None
        finally:
            os.close(fd)
        fd = child
    return fd


def _read_at(folder: int, name: str, limit: int, label: str) -> bytes:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    except FileNotFoundError:
        raise MissingEvidence(f"{label}: missing") from None
    except OSError:
        raise Refused(f"{label}: symlink or unreadable file") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise Refused(f"{label}: not a regular file")
        if info.st_size > limit:
            raise Refused(f"{label}: file too large")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(limit + 1)
    except OSError:
        raise Refused(f"{label}: unreadable file") from None
    finally:
        os.close(fd)
    if len(data) > limit:
        raise Refused(f"{label}: file too large")
    return data


def _read_file(path: Path, limit: int, label: str) -> bytes:
    target = _absolute(path, label)
    folder = _open_dir(target.parent, label)
    try:
        return _read_at(folder, target.name, limit, label)
    finally:
        os.close(folder)


def _constant(_: str) -> object:
    raise ValueError("non-finite number")


def _float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _int(text: str) -> int:
    if len(text.lstrip("-")) > MAX_INT_DIGITS:
        raise ValueError("integer too large")
    return int(text)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def _parse(data: bytes, label: str) -> Row:
    try:
        value: object = json.loads(
            data.decode(),
            parse_constant=_constant,
            parse_float=_float,
            parse_int=_int,
            object_pairs_hook=_unique,
        )
        g.canonical(value).encode()  # Refuses lone surrogates.
    except (ValueError, RecursionError, OverflowError):
        raise Refused(f"{label}: invalid JSON") from None
    if not isinstance(value, dict):
        raise Refused(f"{label}: expected a JSON object")
    return cast(Row, value)


def _parse_rows(data: bytes, label: str) -> list[Row]:
    if data.count(b"\n") + (not data.endswith(b"\n")) > MAX_ROWS:
        raise Refused(f"{label}: too many rows")
    lines = data.removesuffix(b"\n").split(b"\n") if data else []
    return [_parse(line, f"{label}:{i}") for i, line in enumerate(lines, 1)]


def _write_and_close(fd: int, data: bytes) -> None:
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(fd)
    finally:
        os.close(fd)


def _link_new(folder: int, temp: str, name: str) -> None:
    try:
        os.link(temp, name, src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False)
    except FileExistsError:
        raise Refused("output already exists") from None


def write_lock(path: Path, lock: Row) -> None:
    """Publish the lock in one step. An existing file is never replaced.

    ``Refused`` means that no lock was published. ``PublishUncertain`` means that it was.
    If removing the temporary file fails, a hidden ``.tmp`` file can stay beside the output.
    """
    data = (g.canonical(lock) + "\n").encode()
    target = _absolute(path, "output")
    temp = f".{secrets.token_hex(8)}.tmp"
    try:
        folder = _open_dir(target.parent, "output directory")
    except MissingEvidence as exc:
        raise Refused(str(exc)) from None  # An output path is not evidence.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    published = False
    try:
        try:
            fd = os.open(temp, flags, 0o600, dir_fd=folder)
            try:
                _write_and_close(fd, data)
                _link_new(folder, temp, target.name)
                published = True
            finally:
                os.unlink(temp, dir_fd=folder)
            os.fsync(folder)
        finally:
            os.close(folder)
    except OSError:
        if published:
            raise PublishUncertain("lock written, but not confirmed durable") from None
        raise Refused("output could not be written") from None


# ---------------------------------------------------------------------------
# Recipe and registry
# ---------------------------------------------------------------------------

type Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")]
type Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Positive = Annotated[int, Field(gt=0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class Lora(_Strict):
    r: Positive
    lora_alpha: Positive
    lora_dropout: float = Field(ge=0, lt=1)
    target_modules: list[Name] = Field(min_length=1, max_length=64)
    task_type: Name


class BaseArm(_Strict):
    """``A_base`` is evaluated untrained, so it has no training fields."""

    base_model: Name
    base_model_sha256: Sha256


class TrainedArm(BaseArm):
    lora: Lora
    optimizer: Name
    lr: float = Field(gt=0)
    scheduler: Name
    epochs: Positive
    batch_size: Positive
    dtype: Name
    seeds: list[Annotated[int, Field(ge=0)]] = Field(min_length=1, max_length=64)
    # Exact totals for one seed, not upper limits: the trainer cannot stop a run early.
    run_step_count: Positive
    run_token_count: Positive


class RecipeArms(_Strict):
    A_base: BaseArm
    B_openfrontier: TrainedArm
    C_unverified_matched: TrainedArm
    D_swarmlab_verified: TrainedArm


class Recipe(_Strict):
    kind: Literal["swarmlab.loop2_lora_recipe.v1"]
    # Digests of the trainer script and shared chat module that the operator reviewed.
    trainer_sha256: Sha256
    gym_chat_sha256: Sha256
    arms: RecipeArms


class Task(BaseModel):
    """One pack task. ``problem_id`` must already be canonical: lower-case ASCII ``pack:task``."""

    model_config = ConfigDict(extra="ignore", strict=True, frozen=True)

    problem_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}:[a-z0-9][a-z0-9._-]{0,127}$")
    split: Literal["train", "held_out"]
    never_train: bool
    prompt_sha256: Sha256


class _RegistryFile(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, frozen=True)

    tasks: list[Task] = Field(max_length=MAX_ROWS)


def _validate[M: BaseModel](model: type[M], value: Row, label: str) -> M:
    try:
        return model.model_validate(value)
    except ValidationError as exc:
        # An unknown key is attacker-controlled text. Every other location is a schema name.
        where = {
            "unknown field"
            if e["type"] == "extra_forbidden"
            else ".".join(map(str, e["loc"])) or "object"
            for e in exc.errors(include_url=False, include_context=False, include_input=False)
        }
        raise Refused(f"{label}: invalid {', '.join(sorted(where)[:MAX_EXAMPLES])}") from None


def _fold(value: object) -> str:
    """Fold case, width and whitespace, to find held-out names. Never used to accept a name."""
    return "".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def _unversioned(pack: str) -> str:
    """Drop the ``-vN`` suffix, as ``validate_splits`` does."""
    return re.sub(r"-v\d+$", "", pack)


class Tasks:
    """The trusted tasks. Rows are judged against these, not against the submitted registry."""

    def __init__(self, tasks: Collection[Task]) -> None:
        self.all = frozenset(tasks)
        self.packs = {task.problem_id.partition(":")[0] for task in tasks}
        self.train = {task.problem_id for task in tasks if not task.never_train}
        self.held_out = {task.problem_id for task in tasks if task.never_train}
        self.prompts = {task.prompt_sha256 for task in tasks if task.never_train}
        if not self.train or not self.held_out:
            raise MissingEvidence("task packs: need train and held-out tasks")
        pairs = [name.split(":") for name in self.held_out]
        self._held_out_keys = {(_unversioned(pack), task) for pack, task in pairs}
        self._held_out_names = {task for _, task in pairs}

    def names_held_out(self, row: Row) -> str | None:
        """Say how any ID field names a held-out task. A bare name matches it in every pack."""
        bare = False
        parts = _parts(row)
        ids = [_fold(p[k]) for p in parts for k in ("problem_id", "task_id") if p.get(k)]
        packs = {_fold(p[k]) for p in parts for k in ("pack_id", "pack") if p.get(k)}
        for name in ids:
            prefix, sep, task = name.rpartition(":")
            owners = packs | ({prefix} if sep else set[str]())
            if any((_unversioned(owner), task) in self._held_out_keys for owner in owners):
                return "held-out task"
            bare = bare or (not owners and task in self._held_out_names)
        return "bare ID matches a held-out task, so it must name the pack" if bare else None


def load_registry(data: bytes, tasks: Tasks) -> frozenset[Task]:
    """Return the submitted tasks. Refuse contradictory entries and packs that are not trusted."""
    label = "held-out registry"
    if not data.strip():
        raise MissingEvidence(f"{label}: empty")
    entries = _validate(_RegistryFile, _parse(data, label), label).tasks
    seen: set[str] = set()
    for i, entry in enumerate(entries, 1):
        if entry.problem_id.partition(":")[0] not in tasks.packs:
            raise Refused(f"{label}: task {i} is in an unsupported pack")
        if entry.problem_id in seen:
            raise Refused(f"{label}: task {i} is a duplicate")
        if entry.never_train is not (entry.split == "held_out"):
            raise Refused(f"{label}: task {i}: split and never_train disagree")
        seen.add(entry.problem_id)
    if not any(entry.never_train for entry in entries):
        raise MissingEvidence(f"{label}: no held-out tasks")
    return frozenset(entries)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


class Findings:
    """Policy failures by code. Any one of them makes the verdict NO_GO."""

    def __init__(self) -> None:
        self._found: dict[str, list[str]] = {}

    def __bool__(self) -> bool:
        return bool(self._found)

    def add(self, code: Code, detail: str) -> None:
        self._found.setdefault(code, []).append(detail)

    def report(self) -> Row:
        return {
            code: dict(min_count=len(details), first_examples=details[:MAX_EXAMPLES])
            for code, details in sorted(self._found.items())
        }


@dataclass(frozen=True)
class Trainer:
    """Trainer plan and digests of the imported script and chat encoding module."""

    sha256: str
    gym_chat_sha256: str
    plan: Callable[[g.Gym, int], Row]


def check_parity(recipe: Recipe, found: Findings) -> None:
    """Refuse any difference between trained arms, and a base arm on another model."""
    arms = recipe.arms
    reference = arms.B_openfrontier.model_dump()
    for name, arm in (
        ("A_base", arms.A_base),
        ("C_unverified_matched", arms.C_unverified_matched),
        ("D_swarmlab_verified", arms.D_swarmlab_verified),
    ):
        for key, value in arm.model_dump().items():
            if value != reference[key]:
                found.add("ARM_MISMATCH", f"{name} and B_openfrontier differ in {key}")


def check_trainer(recipe: Recipe, plan: Row, found: Findings) -> None:
    """Compare every arm with what the trainer would really run for it."""
    for name, letter in ARMS.items():
        runs = [run for run in plan["runs"] if run["arm"] == letter]
        expected = dict(
            base_model=plan["student"],
            lora=plan["lora"],
            optimizer=plan["optimizer"],
            lr=plan["lr"],
            scheduler=TRAINER_SCHEDULER,
            epochs=plan["epochs"],
            batch_size=plan["batch_size"],
            dtype=plan["dtype"],
            seeds=[run["seed"] for run in runs],
        )
        arm = cast(BaseArm, getattr(recipe.arms, name)).model_dump()
        for key, value in expected.items():
            if key in arm and arm[key] != value:
                found.add("TRAINER_MISMATCH", f"{name}: {key} is not what the trainer uses")
        for key, field in (("run_step_count", "steps"), ("run_token_count", "tokens")):
            if key in arm and {run[field] for run in runs} != {arm[key]}:
                found.add("TRAINER_MISMATCH", f"{name}: {key} is not what the trainer uses")


def _parts(row: Row) -> list[Row]:
    """The row and its metadata, unmerged, so that neither can hide a field of the other."""
    meta: object = row.get("metadata")
    return [row, cast(Row, meta)] if isinstance(meta, dict) else [row]


def _merged(row: Row) -> Row:
    """Row with its metadata. ``canonical_problem_id`` refuses rows where the two conflict."""
    return {**row.get("metadata", {}), **row}


def _registered(row: Row, problems: Collection[str]) -> bool:
    """Whether every ID field is canonical as written and together they name one of ``problems``."""
    for part in _parts(row):
        for key in ("pack_id", "pack", "problem_id", "task_id"):
            value: object = part.get(key)
            if value is not None and value != _fold(value):
                return False
    return d.canonical_problem_id(row) in problems


def _text(content: Any) -> str:
    """The text of one message field, joining text parts."""
    return content if isinstance(content, str) else "".join(p["text"] for p in content)


def _turns(row: Row, *roles: str) -> Iterator[str]:
    """Digest the text of every turn with one of ``roles``, joining text parts."""
    for turn in _merged(row)["messages"]:
        if turn["role"] in roles:
            yield g.digest(_text(turn["content"]))


def _training_texts(row: Row) -> Iterator[str]:
    """Digest every text the student sees or learns, with reasoning and answer apart."""
    yield from _turns(row, "system", "user", "assistant")
    for turn in _merged(row)["messages"]:
        if turn["role"] == "assistant":
            if turn.get("reasoning_content") is not None:
                yield g.digest(_text(turn["reasoning_content"]))
            if joined := _THINK.fullmatch(_text(turn["content"])):
                yield from map(g.digest, joined.groups())


def _held_out(arms: dict[str, list[Row]], tasks: Tasks, found: Findings) -> frozenset[str]:
    """Return every held-out prompt digest: the packs' own and any other wording in the rows."""
    prompts = set(tasks.prompts)
    for letter in ("repo", "harness"):
        for i, row in enumerate(arms[letter], 1):
            where = f"{g.FILES[letter]}:{i}"
            try:
                # Not the system turn: every split may share one system prompt.
                prompts.update(_turns(row, "user"))
                if not _registered(row, tasks.held_out):
                    found.add("UNREGISTERED_TASK", f"{where}: not a held-out pack task")
            except _MALFORMED:
                found.add("PROVENANCE_VIOLATION", f"{where}: unreadable identity or messages")
    return frozenset(prompts)


def _contamination(row: Row, tasks: Tasks, prompts: frozenset[str]) -> Iterator[str]:
    parts = _parts(row)
    if rule := tasks.names_held_out(row):
        yield rule
    if any(p.get(k, False) is not False for p in parts for k in ("never_train", "eval_only")):
        yield "marked never_train or eval_only"
    if any(p.get("split", "train") != "train" for p in parts):
        yield "marked with a split other than train"
    if not prompts.isdisjoint(_training_texts(row)):
        yield "held-out prompt"


def _quarantined(row: Row) -> bool:
    """Find a quarantine marker anywhere. ``classify_data_rights`` reads only some fields."""
    stack: list[object] = [row]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack += cast(dict[object, object], value).keys()
            stack += cast(dict[object, object], value).values()
        elif isinstance(value, list):
            stack += cast(list[object], value)
        elif isinstance(value, str) and value.strip().casefold() in QUARANTINE:
            return True
    return False


def _answer_is_patch(messages: object, digest: str) -> bool:
    """Whether the one final answer, which the student learns, is the patch, raw or fenced.

    ``attest_witness_receipts`` applies the same rule. A test keeps the two equal.
    """
    turns = [t for t in cast(list[Row], messages) if t["role"] == "assistant"]
    final = cast(list[Row], messages)[-1]
    answer: object = final["content"]
    if len(turns) != 1 or final["role"] != "assistant" or not isinstance(answer, str):
        return False
    if g.digest(answer) == digest:
        return True
    header, _, body = answer.partition("\n")
    body = body.rstrip("\n")
    return (
        header in ("```", "```diff", "```patch")
        and body.endswith("\n```")
        and g.digest(body[:-3]) == digest
    )


def _receipts(rows: list[Row], found: Findings) -> list[str] | None:
    """Return the receipt digest of every arm D row, or None if any row lacks a usable one.

    This reads no other field, so a row that fails elsewhere still counts.
    """
    receipts: list[str] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, 1):
        where = f"{g.FILES['D']}:{i}"
        # The row itself comes before its metadata, as in _merged.
        values = [p["witness_receipt_id"] for p in _parts(row) if "witness_receipt_id" in p]
        receipt: object = values[0] if values else None
        if not isinstance(receipt, str) or not _SHA.fullmatch(receipt):
            found.add("PROVENANCE_VIOLATION", f"{where}: missing Witness receipt digest")
            continue
        if receipt in seen:
            found.add("PROVENANCE_VIOLATION", f"{where}: receipt digest used by another row")
        seen.add(receipt)
        receipts.append(receipt)
    return sorted(receipts) if len(receipts) == len(rows) else None


def _witness_gaps(row: Row, letter: str) -> Iterator[str]:
    """B may hold either flag. C must be explicitly unverified and D bound to its patch."""
    data = _merged(row)
    if letter in "CD" and data.get("witness_verified") is not (letter == "D"):
        yield "wrong witness_verified for this arm"
    if letter != "D":
        return
    try:
        patch = d.witness_binding(row)[2]
    except ValueError:
        patch = None
    if patch is None or data.get("witness_patch_sha256") != patch:
        yield "Witness patch digest does not match the row"
    elif not _answer_is_patch(data["messages"], patch):
        yield "final answer is not the Witness patch"


def check_rows(arms: dict[str, list[Row]], tasks: Tasks, found: Findings) -> frozenset[str]:
    """Check every training row. Return the held-out prompt digests."""
    prompts = _held_out(arms, tasks, found)
    for letter in TRAINED:
        for i, row in enumerate(arms[letter], 1):
            where = f"{g.FILES[letter]}:{i}"
            if _quarantined(row):
                found.add("RIGHTS_VIOLATION", f"{where}: quarantine marker")
            try:
                # First, because the later checks raise on conflicting or unreadable fields.
                for rule in _contamination(row, tasks, prompts):
                    found.add("CONTAMINATION_DETECTED", f"{where}: {rule}")
                if d.classify_data_rights(row) is not d.DataRightsLane.GREEN:
                    found.add("RIGHTS_VIOLATION", f"{where}: not GREEN open_weight_oss")
                if not _registered(row, tasks.train):
                    found.add("UNREGISTERED_TASK", f"{where}: not a train pack task")
                for rule in _witness_gaps(row, letter):
                    found.add("PROVENANCE_VIOLATION", f"{where}: {rule}")
            except _MALFORMED:
                found.add("PROVENANCE_VIOLATION", f"{where}: unreadable identity or messages")
    return prompts


def _shard_names() -> list[str]:
    return [f"{Path(g.FILES[a]).stem}.seed-{s}.jsonl" for a in TRAINED for s in g.SEEDS]


def check_shards(
    snapshot: Path, export: dict[str, bytes], prompts: frozenset[str], found: Findings
) -> Row:
    """Bind every shard to its rows by repeating the export. Return the shard records.

    The export is repeated in the reasoning mode that the export manifest declares.
    """
    label = "export_manifest.json"
    mode = _parse(export[label], label).get("reasoning_mode")
    counts: dict[str, int] = {}
    for name in _shard_names():
        rows = _parse_rows(export[name], name)
        counts[name] = len(rows)
        for i, row in enumerate(rows, 1):
            try:
                hit = not prompts.isdisjoint(_training_texts(row))
            except _MALFORMED:
                found.add("SHARD_MISMATCH", f"{name}:{i}: unreadable messages")
                continue
            if hit:
                found.add("CONTAMINATION_DETECTED", f"{name}:{i}: held-out prompt")
    report: Row | None = None
    if mode not in ("think_tags", "field"):
        found.add("SHARD_MISMATCH", f"{label}: invalid reasoning_mode")
    else:
        try:
            # A dry run validates and hashes, but writes nothing.
            report = export_gym_sft(
                snapshot, snapshot.with_name("unpublished"), g.SEEDS, cast(str, mode), dry_run=True
            )
        except _MALFORMED as exc:
            found.add("ABLATION_REFUSED", f"export_gym_sft: {_reason(exc)}")
    if report is not None and export[label] != (g.canonical(report) + "\n").encode():
        found.add("SHARD_MISMATCH", f"{label}: not the export of this ablation")
    shards: Row = {}
    for letter in TRAINED:
        for seed in g.SEEDS:
            name = f"{Path(g.FILES[letter]).stem}.seed-{seed}.jsonl"
            digest = hashlib.sha256(export[name]).hexdigest()
            matches = None if report is None else digest == report["shards"][name]["sha256"]
            if matches is False:
                found.add("SHARD_MISMATCH", f"{name}: not the export of its source rows")
            # rows and sha256 describe the supplied file. arm, seed and source follow from its
            # name. matches_source is null if the export could not be repeated.
            shards[name] = dict(
                arm=next(arm for arm, short in ARMS.items() if short == letter),
                seed=seed,
                rows=counts[name],
                sha256=digest,
                source=g.FILES[letter],
                matches_source=matches,
            )
    return shards


def _reason(exc: Exception) -> str:
    """Rule text from the exporter, ``preflight`` and ``plan``, which never quote row data."""
    return str(exc) if isinstance(exc, ValueError) else "malformed ablation"


# ---------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------


def _read_ablation(path: Path) -> dict[str, bytes]:
    folder = _open_dir(path, "ablation directory")
    try:
        names = ["manifest.json", *g.FILES.values()]
        limits = [MAX_DOC_BYTES] + [MAX_JSONL_BYTES] * len(g.FILES)
        return {n: _read_at(folder, n, k, n) for n, k in zip(names, limits, strict=True)}
    finally:
        os.close(folder)


def _read_export(path: Path) -> dict[str, bytes]:
    folder = _open_dir(path, "export directory")
    try:
        limits = {"export_manifest.json": MAX_DOC_BYTES}
        limits.update(dict.fromkeys(_shard_names(), MAX_JSONL_BYTES))
        files = {n: _read_at(folder, n, limit, n) for n, limit in limits.items()}
        with os.scandir(folder) as entries:
            if any(entry.name not in files for entry in entries):
                raise Refused("export directory: unexpected files")
        return files
    finally:
        os.close(folder)


def build_lock(
    *,
    recipe_path: Path,
    ablation_dir: Path,
    export_dir: Path,
    registry_path: Path | None,
    trainer: Trainer,
    tasks: Collection[Task],
) -> Row:
    """Run every check and return the lock, READY or NO_GO.

    ``tasks`` must come from the pack files, never from the submitted registry.

    Raises ``MissingEvidence`` or ``Refused`` if an input cannot be judged at all.
    ``sha256`` covers the canonical JSON of every other field.
    """
    if registry_path is None:
        raise MissingEvidence("held-out registry: not given")
    registry_bytes = _read_file(registry_path, MAX_DOC_BYTES, "held-out registry")
    trusted = Tasks(tasks)
    registry = load_registry(registry_bytes, trusted)
    recipe_bytes = _read_file(recipe_path, MAX_DOC_BYTES, "recipe")
    recipe = _validate(Recipe, _parse(recipe_bytes, "recipe"), "recipe")
    ablation = _read_ablation(ablation_dir)
    export = _read_export(export_dir)
    _parse(ablation["manifest.json"], "manifest.json")  # preflight parses less strictly.
    arms = {letter: _parse_rows(ablation[file], file) for letter, file in g.FILES.items()}

    found = Findings()
    check_parity(recipe, found)
    if recipe.trainer_sha256 != trainer.sha256:
        found.add("TRAINER_MISMATCH", "trainer_sha256 is not the digest of the trainer")
    if recipe.gym_chat_sha256 != trainer.gym_chat_sha256:
        found.add("TRAINER_MISMATCH", "gym_chat_sha256 is not the digest of the chat module")
    if extra := len(registry - trusted.all):
        found.add("REGISTRY_MISMATCH", f"{extra} supplied entries do not match a pack task")
    if missing := len(trusted.all - registry):
        found.add("REGISTRY_MISMATCH", f"{missing} pack tasks have no matching entry")
    prompts = check_rows(arms, trusted, found)
    receipts = _receipts(arms["D"], found)
    plan: Row | None = None
    # preflight and the exporter open files by path, so give them private copies of the
    # exact bytes checked above.
    with TemporaryDirectory() as temp:
        snapshot = Path(temp).resolve() / "ablation"
        snapshot.mkdir()
        for name, data in ablation.items():
            (snapshot / name).write_bytes(data)
        try:
            plan = trainer.plan(g.preflight(snapshot / "manifest.json"), sys.maxsize)
        except _MALFORMED as exc:
            found.add("ABLATION_REFUSED", f"trainer preflight: {_reason(exc)}")
        shards = check_shards(snapshot, export, prompts, found)
    if plan is not None:
        check_trainer(recipe, plan, found)

    base_models = {arm["base_model_sha256"] for arm in recipe.arms.model_dump().values()}
    lock: Row = dict(
        kind=LOCK_KIND,
        verdict=NO_GO if found else READY,
        spending_authorized=False,
        findings=found.report(),
        notes=list(NOTES),
        recipe_sha256=hashlib.sha256(recipe_bytes).hexdigest(),
        registry=dict(
            # Of the supplied file.
            sha256=hashlib.sha256(registry_bytes).hexdigest(),
            tasks=len(registry),
            # Of the tasks derived from the packs, sorted by ID. The rows were judged by these.
            pack_tasks_sha256=g.digest(
                g.canonical(
                    [t.model_dump() for t in sorted(trusted.all, key=lambda t: t.problem_id)]
                )
            ),
            pack_train_tasks=len(trusted.train),
            pack_held_out_tasks=len(trusted.held_out),
        ),
        # Of the trainer in this checkout, not the digest that the recipe claims.
        trainer_sha256=trainer.sha256,
        gym_chat_sha256=trainer.gym_chat_sha256,
        # What the trainer would run, not the recipe. Null when the trainer would refuse the data, so the recipe was not compared with it.
        training_plan=plan,
        required_max_steps=sum(run["steps"] for run in plan["runs"]) if plan else None,
        # Null when the arms name different digests.
        base_model_sha256=base_models.pop() if len(base_models) == 1 else None,
        # The digest inside manifest.json, which the trainer prints. Null like training_plan.
        ablation_manifest_sha256=plan["manifest_sha256"] if plan else None,
        ablation_manifest_file_sha256=hashlib.sha256(ablation["manifest.json"]).hexdigest(),
        export_manifest_file_sha256=hashlib.sha256(export["export_manifest.json"]).hexdigest(),
        arms={
            name: dict(
                source=g.FILES[letter],
                source_sha256=hashlib.sha256(ablation[g.FILES[letter]]).hexdigest(),
                rows=len(arms[letter]),
                trained=letter in TRAINED,
            )
            for name, letter in ARMS.items()
        },
        # Over the sorted receipt digests of every D_swarmlab_verified row, repeats included.
        # Null if any row has no well-formed one.
        witness_receipts_sha256=None if receipts is None else g.digest(g.canonical(receipts)),
        shards=shards,
    )
    lock["sha256"] = g.digest(g.canonical(lock))
    return lock
