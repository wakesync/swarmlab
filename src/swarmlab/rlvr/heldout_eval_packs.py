"""Materialize and verify the held-out Gym evaluation splits, offline.

A bundle is a directory holding exactly three files:

- ``held_out_repo.jsonl``: held-out tasks in the standard multi-turn tool harness
- ``held_out_harness.jsonl``: held-out tasks in a tool-free, single-shot diff harness
- ``heldout_manifest.json``: digests, per-pack task lists and train exclusion hashes

Each held-out task is in exactly one split. ``distill.validate_splits`` refuses a problem
that appears in both, and ``student_error_analysis`` assigns each task to one split. Tasks
are ranked by the SHA-256 of their ID and dealt alternately, separately for each pack.

Rows are prompts, not graded attempts. An evaluation run adds the answer, the attempt
IDs and the provenance that ``distill.build_ablation`` requires. ``gym_eval`` accepts
exactly eight tasks from two packs, which the CPU and ticket rows here satisfy. The full
24-task, three-pack bundle needs a change there first.

The pack locks are pinned here, so any pack change stops the build until it is reviewed.
Hashes detect changes, not authorship. Hidden tests are hashed but never put in a prompt.
"""

import errno
import hashlib
import os
import secrets
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.secret_guard import detect_in_object
from swarmlab.rlvr._bounded import loads_strict_json, scandir_bounded_names
from swarmlab.rlvr.distill import canonical_problem_id, validate_splits
from swarmlab.rlvr.gym_eval import FILES, canonical, digest

Row = dict[str, Any]
Verdict = Literal["VERIFIED", "REFUSED", "INCOMPLETE"]

PROBLEMS = Path(__file__).resolve().parents[3] / "problems"
SCHEMA_VERSION = "swarmlab.gym_heldout_splits.v1"
REPO, HARNESS = "held_out_repo", "held_out_harness"
REPO_FILE, HARNESS_FILE = FILES["repo"], FILES["harness"]
SPLIT_FILES = {REPO: REPO_FILE, HARNESS: HARNESS_FILE}
MANIFEST = "heldout_manifest.json"
BUNDLE_FILES = (REPO_FILE, HARNESS_FILE, MANIFEST)

MAX_FILE_BYTES = 8 << 20
MAX_ENTRIES = 1024
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


class HeldoutError(Exception):
    """Base error. Messages hold only fixed text, trusted names and row numbers."""


class RefusedError(HeldoutError):
    """The packs, bundle or output break a rule."""


class IncompleteError(HeldoutError):
    """The bundle or one of its files is missing."""


class AccessError(HeldoutError):
    """The filesystem failed, so nothing was judged."""


# Packs ---------------------------------------------------------------------


@dataclass(frozen=True)
class PackPin:
    lock_sha256: str
    train: int
    held_out: int
    adapter: str
    verifier: str
    materializer: str
    accept: str
    # Import roots the pack worker permits. Empty for the ticket pack.
    imports: tuple[str, ...] = ()


_IMPORTS = (
    "collections",
    "bisect",
    "heapq",
    "itertools",
    "math",
    "statistics",
    "array",
    "functools",
)
OSS = "oss-ticket-pack-v1"
PACKS = {
    "algo-opt-pack-v1": PackPin(
        "9057856a9069d23b4cc57c8f2eb89aa5a7abe4f8d12981d43b9d0840587d5f39",
        16,
        16,
        "swarmlab.adapters.algo_opt_pack",
        "verify_candidate",
        "materialize_task",
        "verdict == 'pass' and improved",
        _IMPORTS,
    ),
    "cpu-perf-regression-v1": PackPin(
        "72c4d8b26e0c59e22b5b81898572767773c43d77932ed404a59ba06d093c52bb",
        8,
        4,
        "swarmlab.adapters.cpu_perf_regression",
        "verify_candidate",
        "materialize_task",
        "verdict == 'pass' and improved",
        _IMPORTS,
    ),
    OSS: PackPin(
        "438b4ef00a2933e73ff73d29bc8598f56f2017aa7d802a3ac2d3413e5a644b5a",
        8,
        4,
        "swarmlab.adapters.oss_ticket_pack",
        "verify_ticket_patch",
        "materialize_ticket",
        "passed",
    ),
}


@dataclass(frozen=True)
class GymTask:
    pack: str
    name: str
    family: str
    held_out: bool
    filename: str
    source: str
    goal: str
    rules: tuple[str, ...]
    # Public files as (name, text). Never the hidden tests or grader cases.
    public: tuple[tuple[str, str], ...]
    test_cmd: str
    source_sha256: str
    frozen_sha256: dict[str, str]

    @property
    def problem_id(self) -> str:
        return f"{self.pack}:{self.name}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _strict_object(data: bytes, role: str) -> Row:
    """Parse one JSON object. Refuse duplicate keys, NaN, infinities and lone surrogates."""
    try:
        value: object = loads_strict_json(data.decode("utf-8"), object_pairs_hook=_unique)
        canonical(value).encode("utf-8")
    except (ValueError, RecursionError):
        raise RefusedError(f"{role}: not strict JSON") from None
    if not isinstance(value, dict):
        raise RefusedError(f"{role}: not a JSON object")
    return cast(Row, value)


@contextmanager
def _directory(path: Path, role: str) -> Generator[int]:
    """Open a directory one component at a time, following no symlink."""
    if ".." in path.parts:
        raise RefusedError(f"{role}: parent traversal")
    full = path.absolute()
    fd = -1
    try:
        try:
            fd = os.open(full.anchor, _DIR_FLAGS)
            for part in full.parts[1:]:
                child = os.open(part, _DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
        except FileNotFoundError:
            raise IncompleteError(f"{role}: missing directory") from None
        except OSError as exc:
            raise _open_error(exc, role) from None
        except ValueError:
            raise RefusedError(f"{role}: invalid path") from None
        yield fd
    finally:
        if fd >= 0:
            os.close(fd)


def _open_error(exc: OSError, role: str) -> HeldoutError:
    # A symlink gives ELOOP or ENOTDIR. A socket gives ENXIO.
    if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENXIO):
        return RefusedError(f"{role}: symlink or special file")
    return AccessError(f"{role}: cannot be opened")


def _names(folder: int, role: str) -> list[str]:
    try:
        return scandir_bounded_names(folder, max_entries=MAX_ENTRIES)
    except ValueError:
        raise RefusedError(f"{role}: too many entries") from None
    except OSError:
        raise AccessError(f"{role}: cannot be listed") from None


def _read(folder: int, name: str, role: str) -> bytes:
    """Read one bounded regular file without following a link or blocking on a FIFO."""
    try:
        fd = os.open(name, _READ_FLAGS, dir_fd=folder)
    except FileNotFoundError:
        raise IncompleteError(f"{role}: missing file") from None
    except OSError as exc:
        raise _open_error(exc, role) from None
    try:
        # Checked before fdopen, which raises its own error for a directory.
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise RefusedError(f"{role}: symlink or special file")
        if info.st_size > MAX_FILE_BYTES:
            raise RefusedError(f"{role}: too large")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
    except OSError:
        raise AccessError(f"{role}: cannot be read") from None
    finally:
        os.close(fd)
    if len(data) > MAX_FILE_BYTES:
        raise RefusedError(f"{role}: too large")
    return data


def _pack_files(problems: Path, pack: str) -> dict[str, bytes]:
    """Read a whole pack and check every file against the pinned lock."""
    files: dict[str, bytes] = {}
    with _directory(problems / pack, pack) as root:
        for name in _names(root, pack):
            if not stat.S_ISDIR(os.stat(name, dir_fd=root, follow_symlinks=False).st_mode):
                files[name] = _read(root, name, pack)
                continue
            try:
                folder = os.open(name, _DIR_FLAGS, dir_fd=root)
            except OSError as exc:
                raise _open_error(exc, pack) from None
            try:
                children = _names(folder, pack)
                if not children:
                    # The lock lists only files, so it cannot reveal an empty directory.
                    raise RefusedError(f"{pack}: empty directory")
                for child in children:
                    files[f"{name}/{child}"] = _read(folder, child, pack)
            finally:
                os.close(folder)
    lock = files.pop("lock.json", b"")
    if _sha(lock) != PACKS[pack].lock_sha256:
        raise RefusedError(f"{pack}: lock drift")
    hashes = _strict_object(lock, f"{pack} lock")
    if pack == OSS:
        hashes = cast(Row, hashes["sha256"])
    if {name: _sha(data) for name, data in files.items()} != hashes:
        raise RefusedError(f"{pack}: file drift")
    return files


def _perf_task(pack: str, entry: Row, files: dict[str, bytes]) -> GymTask:
    name = cast(str, entry["task_id"])
    source = files[f"{name}/target.py"]
    imports = ", ".join(PACKS[pack].imports)
    return GymTask(
        pack=pack,
        name=name,
        family=entry.get("problem_family", f"{pack}:{name}"),
        held_out=entry["split"] == "held_out",
        filename="target.py",
        source=source.decode(),
        goal="Make `solve` in `target.py` run faster without changing any result.",
        rules=(
            "Keep the signature and the exact ordered output of `solve`, edge cases included.",
            "Inputs are immutable. Do not use external state.",
            f"Import only from: {imports}.",
            "A change counts only if its median speedup is at least 1.15x.",
        ),
        public=(("test_public.py", files[f"{name}/test_public.py"].decode()),),
        test_cmd="python3 -B -m unittest",
        source_sha256=_sha(source),
        frozen_sha256={
            "bench.py": _sha(files["bench.py"]),
            **{
                f"{name}/{file}": _sha(files[f"{name}/{file}"])
                for file in ("hidden_tests.py", "test_public.py")
            },
        },
    )


def _ticket_task(name: str, entry: Row, files: dict[str, bytes]) -> GymTask:
    source = files[f"{name}/{name}.py.txt"]
    frozen = ("cases.json", "public.py.txt", "regression.py.txt", "ticket.json")
    return GymTask(
        pack=OSS,
        name=name,
        family=f"{OSS}:{name}",
        held_out=entry["split"] == "held_out",
        filename=f"{name}.py",
        source=source.decode(),
        goal=f"{entry['title']}\n{entry['description']}",
        rules=(
            "Fix the root cause, not only the shown examples.",
            "`public.py` passes today and must keep passing.",
            "`regression.py` fails today and must pass.",
        ),
        public=tuple(
            (file, files[f"{name}/{file}.txt"].decode()) for file in ("public.py", "regression.py")
        ),
        test_cmd=entry["test_cmd"],
        source_sha256=_sha(source),
        frozen_sha256={
            "bases.json": _sha(files["bases.json"]),
            **{f"{name}/{file}": _sha(files[f"{name}/{file}"]) for file in frozen},
        },
    )


def _pack_tasks(problems: Path, pack: str) -> list[GymTask]:
    files = _pack_files(problems, pack)
    entries: dict[str, Row] = {}
    if pack == OSS:
        for name in _strict_object(files["bases.json"], f"{pack} bases"):
            entries[name] = _strict_object(files[f"{name}/ticket.json"], f"{pack} ticket")
            if entries[name]["ticket_id"] != name:
                raise RefusedError(f"{pack}: task ID drift")
        tasks = [_ticket_task(name, entry, files) for name, entry in entries.items()]
    else:
        manifest = _strict_object(files["manifest.json"], f"{pack} manifest")
        rows = cast(list[Row], manifest["tasks"])
        entries = {row["task_id"]: row for row in rows}
        if len(entries) != len(rows):
            raise RefusedError(f"{pack}: duplicate task")
        tasks = [_perf_task(pack, entry, files) for entry in rows]
    if set(entries) != {name.partition("/")[0] for name in files if "/" in name}:
        raise RefusedError(f"{pack}: task list does not match its directories")
    for entry in entries.values():
        if entry["split"] not in ("train", "held_out") or entry["never_train"] is not (
            entry["split"] == "held_out"
        ):
            raise RefusedError(f"{pack}: split and never_train disagree")
    pin = PACKS[pack]
    held = sum(task.held_out for task in tasks)
    if (len(tasks) - held, held) != (pin.train, pin.held_out):
        raise RefusedError(f"{pack}: train or held-out count drift")
    return tasks


def load_gym_tasks(problems: Path = PROBLEMS) -> list[GymTask]:
    """Load every train and held-out task after checking each pack against its pinned lock."""
    tasks: list[GymTask] = []
    for pack in PACKS:
        try:
            tasks += _pack_tasks(problems, pack)
        except IncompleteError:
            raise RefusedError(f"{pack}: missing pack") from None
        except OSError:
            raise AccessError(f"{pack}: cannot be read") from None
        except (KeyError, TypeError, ValueError, AttributeError):
            raise RefusedError(f"{pack}: malformed pack") from None
    train, held = ({t.problem_id for t in tasks if t.held_out is side} for side in (False, True))
    sources = [{t.source_sha256 for t in tasks if t.held_out is side} for side in (False, True)]
    if train & held or sources[0] & sources[1] or len(train) + len(held) != len(tasks):
        raise RefusedError("packs: train and held-out tasks overlap")
    return tasks


# Harnesses -----------------------------------------------------------------


@dataclass(frozen=True)
class Harness:
    harness_id: str
    interaction: str
    output: str
    system: str


STANDARD = Harness(
    "swarmlab-standard-v1",
    "multi_turn_tools",
    "workspace_edit",
    "You are a software engineer working in a source checkout with no network access.\n"
    "Tools: bash, read_file, write_file, edit_file, search, finish. Call one tool per turn.\n"
    "Call finish when your change is ready. An independent verifier then grades the git diff "
    "of your checkout. Your own claims about the result are ignored.",
)
SINGLE_SHOT = Harness(
    "swarmlab-single-shot-diff-v1",
    "single_shot_no_tools",
    "raw_unified_diff",
    "You are a patch generator. You get one message and send one reply.\n"
    "You cannot run code, open files or ask questions. "
    "Your entire reply is applied as a patch, byte for byte.",
)
HARNESSES = {REPO: STANDARD, HARNESS: SINGLE_SHOT}


def _block(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"


def _standard_prompt(task: GymTask) -> str:
    files = [(task.filename, task.source), *task.public]
    shown = "\n".join(f"{name}:\n```python\n{_block(text)}```\n" for name, text in files)
    rules = "\n".join(f"- {rule}" for rule in task.rules)
    return (
        f"{task.goal}\n\n{rules}\n"
        f"- Edit only `{task.filename}`. Remove any scratch file before you finish.\n\n"
        f"The checkout contains:\n\n{shown}\n"
        f"Check your work with `{task.test_cmd}`, then call finish.\n"
    )


def _single_shot_prompt(task: GymTask) -> str:
    name = task.filename
    rules = "\n".join(
        f"{number}. {rule}"
        for number, rule in enumerate(
            (
                "Reply with one unified diff and nothing else: no prose and no code fences.",
                f"The first two lines are exactly `--- a/{name}` and `+++ b/{name}`.",
                "Hunk line numbers and counts are exact. Context lines match the file exactly.",
                "Every line inside a hunk starts with a space, `+` or `-`, blank lines included.",
                f"Change no file other than `{name}`. End the reply with a newline.",
                *task.rules,
            ),
            1,
        )
    )
    references = "".join(
        f'<reference path="{file}">\n{_block(text)}</reference>\n' for file, text in task.public
    )
    return (
        f"<constraints>\n{rules}\n</constraints>\n"
        f'<file path="{name}">\n{_block(task.source)}</file>\n'
        f"{references}"
        f"<request>\n{task.goal}\n</request>\n"
    )


def render_row(task: GymTask, split: str) -> Row:
    """Render one held-out task in the harness that owns ``split``."""
    if not task.held_out:
        raise RefusedError("train task cannot be rendered for evaluation")
    harness, pin = HARNESSES[split], PACKS[task.pack]
    return dict(
        problem_id=task.problem_id,
        pack_id=task.pack,
        task_id=task.name,
        problem_family=task.family,
        repo_id=task.problem_id,
        harness_id=harness.harness_id,
        split=split,
        never_train=True,
        system_prompt=harness.system,
        prompt=_standard_prompt(task) if split == REPO else _single_shot_prompt(task),
        expected_verifier_contract=dict(
            interaction=harness.interaction,
            output=harness.output,
            submission="unified_diff",
            editable_path=task.filename,
            materializer=f"{pin.adapter}.{pin.materializer}",
            verifier=f"{pin.adapter}.{pin.verifier}",
            requires_allow_held_out=True,
            accept=pin.accept,
            frozen_sha256=task.frozen_sha256,
        ),
        source_sha256=task.source_sha256,
    )


def evaluation_messages(row: Row) -> list[Row]:
    """The chat turns to send to the student for one row."""
    return [
        dict(role="system", content=row["system_prompt"]),
        dict(role="user", content=row["prompt"]),
    ]


def to_decontamination_row(row: Row, *, assistant_text: str = "No answer.") -> Row:
    """Project one split row into the chat schema that ``decontamination.check`` accepts.

    The audit requires an assistant turn and refuses the verifier contract and other fields
    it does not know. Pass the student's reply as ``assistant_text`` to audit it too. The
    system prompt is kept, so training rows that share this harness are reported.
    """
    identity = (
        "problem_id",
        "pack_id",
        "task_id",
        "problem_family",
        "repo_id",
        "harness_id",
        "split",
    )
    return dict(
        **{key: row[key] for key in identity},
        messages=[*evaluation_messages(row), dict(role="assistant", content=assistant_text)],
    )


# Bundle --------------------------------------------------------------------


def assign_splits(tasks: Sequence[GymTask]) -> dict[str, list[GymTask]]:
    """Deal each pack's held-out tasks alternately, in order of the hash of their ID."""
    splits: dict[str, list[GymTask]] = {REPO: [], HARNESS: []}
    for pack in PACKS:
        held = [task for task in tasks if task.pack == pack and task.held_out]
        held.sort(key=lambda task: digest(task.problem_id))
        splits[REPO] += held[::2]
        splits[HARNESS] += held[1::2]
    return {
        split: sorted(found, key=lambda task: task.problem_id) for split, found in splits.items()
    }


def _ids(tasks: Sequence[GymTask]) -> list[str]:
    return sorted(task.problem_id for task in tasks)


def _exclusion(tasks: Sequence[GymTask]) -> Row:
    """Hashes that anyone with the packs can recompute to confirm that no train task leaked."""
    train = [task for task in tasks if not task.held_out]
    held = [task for task in tasks if task.held_out]
    return dict(
        train_tasks=len(train),
        held_out_tasks=len(held),
        overlap=len({*_ids(train)} & {*_ids(held)}),
        train_ids_sha256=digest(canonical(_ids(train))),
        held_out_ids_sha256=digest(canonical(_ids(held))),
        train_sources_sha256=digest(canonical(sorted(t.source_sha256 for t in train))),
        held_out_sources_sha256=digest(canonical(sorted(t.source_sha256 for t in held))),
        # Held-out tasks whose bare name is a train task elsewhere. Only the pack tells them apart.
        shared_bare_names={
            h.problem_id: sorted(t.problem_id for t in train if t.name == h.name)
            for h in held
            if any(t.name == h.name for t in train)
        },
    )


def _seal(manifest: Row) -> bytes:
    return (canonical({**manifest, "sha256": digest(canonical(manifest))}) + "\n").encode()


def render_bundle(tasks: Sequence[GymTask]) -> dict[str, bytes]:
    """Render the three files. The same packs always give the same bytes."""
    splits = assign_splits(tasks)
    files = {
        SPLIT_FILES[split]: "".join(
            canonical(render_row(task, split)) + "\n" for task in found
        ).encode()
        for split, found in splits.items()
    }
    packs: Row = {}
    for pack, pin in PACKS.items():
        own = [task for task in tasks if task.pack == pack]
        packs[pack] = dict(
            lock_sha256=pin.lock_sha256,
            train_tasks=sum(not task.held_out for task in own),
            train_ids_sha256=digest(canonical(_ids([t for t in own if not t.held_out]))),
            held_out=_ids([task for task in own if task.held_out]),
            **{
                split: _ids([t for t in found if t.pack == pack]) for split, found in splits.items()
            },
        )
    files[MANIFEST] = _seal(
        dict(
            schema_version=SCHEMA_VERSION,
            never_train=True,
            splits={
                SPLIT_FILES[split]: dict(rows=len(found), sha256=_sha(files[SPLIT_FILES[split]]))
                for split, found in splits.items()
            },
            harnesses={
                split: dict(
                    harness_id=harness.harness_id,
                    interaction=harness.interaction,
                    output=harness.output,
                )
                for split, harness in HARNESSES.items()
            },
            packs=packs,
            train_exclusion=_exclusion(tasks),
        )
    )
    return files


def _rows(data: bytes, role: str) -> list[Row]:
    if not data.endswith(b"\n"):
        raise RefusedError(f"{role}: empty or truncated")
    rows: list[Row] = []
    for number, line in enumerate(data[:-1].split(b"\n"), 1):
        row = _strict_object(line, f"{role} row {number}")
        if canonical(row).encode() != line:
            raise RefusedError(f"{role} row {number}: not canonical JSON")
        rows.append(row)
    return rows


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _check_row(row: Row, split: str, tasks: dict[str, GymTask], role: str) -> None:
    try:
        problem = canonical_problem_id(row)
    except (ValueError, TypeError, AttributeError):
        raise RefusedError(f"{role}: invalid task identity") from None
    task = tasks.get(problem or "")
    if task is None or row.get("problem_id") != task.problem_id:
        raise RefusedError(f"{role}: unknown or unscoped task")
    if not task.held_out:
        raise RefusedError(f"{role}: train task in a held-out split")
    texts = [row.get("system_prompt"), row.get("prompt")]
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise RefusedError(f"{role}: missing prompt")
    if split == HARNESS:
        standard = render_row(task, REPO)
        contract: object = row.get("expected_verifier_contract")
        if (
            _fold(row["prompt"]) == _fold(standard["prompt"])
            or _fold(row["system_prompt"]) == _fold(standard["system_prompt"])
            or row.get("harness_id") == standard["harness_id"]
            or not isinstance(contract, dict)
            or any(
                cast(Row, contract).get(key) == standard["expected_verifier_contract"][key]
                for key in ("interaction", "output")
            )
        ):
            raise RefusedError(f"{role}: harness does not differ from the standard harness")
    if row.get("split") != split or row.get("harness_id") != HARNESSES[split].harness_id:
        raise RefusedError(f"{role}: wrong split or harness")


def _leakage_row(problem: str, family: str, harness: str, messages: list[Row]) -> Row:
    return dict(
        problem_id=problem,
        problem_family=family,
        repo_id=problem,
        root_attempt_id=problem,
        harness_id=harness,
        messages=messages,
    )


def check_bundle(files: dict[str, bytes], tasks: Sequence[GymTask]) -> Row:
    """Check bundle bytes against the packs and return the manifest, or raise ``RefusedError``."""
    manifest = _strict_object(files[MANIFEST], MANIFEST)
    body = {key: value for key, value in manifest.items() if key != "sha256"}
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RefusedError(f"{MANIFEST}: unsupported schema version")
    if manifest.get("sha256") != digest(canonical(body)):
        raise RefusedError(f"{MANIFEST}: digest mismatch")
    known = {task.problem_id: task for task in tasks}
    parsed: dict[str, list[Row]] = {}
    sealed: Row = {}
    for split, name in SPLIT_FILES.items():
        parsed[split] = _rows(files[name], name)
        sealed[name] = dict(rows=len(parsed[split]), sha256=_sha(files[name]))
    if manifest.get("splits") != sealed:
        raise RefusedError(f"{MANIFEST}: split digest or row count mismatch")
    for split, rows in parsed.items():
        for number, row in enumerate(rows, 1):
            _check_row(row, split, known, f"{SPLIT_FILES[split]} row {number}")
    found = sorted(row["problem_id"] for rows in parsed.values() for row in rows)
    if found != _ids([task for task in tasks if task.held_out]):
        raise RefusedError("bundle: held-out tasks are missing or repeated")
    train = [
        _leakage_row(
            t.problem_id, t.family, "train", [dict(role="user", content=_standard_prompt(t))]
        )
        for t in tasks
        if not t.held_out
    ]
    held = [
        [
            _leakage_row(
                row["problem_id"],
                known[row["problem_id"]].family,
                row["harness_id"],
                evaluation_messages(row),
            )
            for row in parsed[split]
        ]
        for split in (REPO, HARNESS)
    ]
    try:
        validate_splits(train, *held)
    except ValueError:
        raise RefusedError("bundle: identity or content leaks across splits") from None
    if detect_in_object(list(parsed.values())):
        # distill refuses to publish such rows, so the evaluation could never use them.
        raise RefusedError("bundle: credential-like text in a row")
    # The checks above name the fault. This one admits no other difference.
    if files != render_bundle(tasks):
        raise RefusedError("bundle: differs from the splits derived from the packs")
    return manifest


# Publication and verification ----------------------------------------------


def _publish(files: dict[str, bytes], output: Path) -> None:
    """Place the files in a new directory in one step, or leave nothing behind."""
    if ".." in output.parts or not output.name:
        raise RefusedError("output: invalid path")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    staging = f".heldout-{secrets.token_hex(8)}"
    full = output.absolute()
    with _directory(full.parent, "output parent") as parent:
        try:
            os.stat(full.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            raise AccessError("output: cannot be checked") from None
        else:
            raise RefusedError("output: already exists")
        placed = False
        try:
            os.mkdir(staging, 0o755, dir_fd=parent)
            folder = os.open(staging, _DIR_FLAGS, dir_fd=parent)
            try:
                for name, data in files.items():
                    with os.fdopen(os.open(name, flags, 0o644, dir_fd=folder), "wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                os.fsync(folder)
            finally:
                os.close(folder)
            # Naming the parent by its open handle keeps a swapped path out of the rename.
            handle = Path(f"/proc/self/fd/{parent}")
            base = handle if handle.is_dir() else full.parent
            atomic_place_new(base / staging, base / full.name)
            placed = True
            with suppress(OSError):
                os.fsync(parent)
        except FileExistsError:
            raise RefusedError("output: already exists") from None
        except OSError:
            raise AccessError("output: cannot be written") from None
        finally:
            if not placed:
                _discard(parent, staging, files)


def _discard(parent: int, staging: str, files: dict[str, bytes]) -> None:
    with suppress(OSError):
        folder = os.open(staging, _DIR_FLAGS, dir_fd=parent)
        try:
            for name in files:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=folder)
        finally:
            os.close(folder)
        os.rmdir(staging, dir_fd=parent)


def build_heldout_bundle(output: Path, problems: Path = PROBLEMS) -> Row:
    """Write a checked bundle to the new directory ``output`` and return its manifest."""
    tasks = load_gym_tasks(problems)
    files = render_bundle(tasks)
    manifest = check_bundle(files, tasks)
    try:
        _publish(files, output)
    except IncompleteError:
        raise AccessError("output parent: missing directory") from None
    return manifest


@dataclass(frozen=True)
class Verification:
    verdict: Verdict
    reason: str
    manifest_sha256: str | None = None
    rows: dict[str, int] | None = None


def _read_bundle(bundle: Path) -> dict[str, bytes]:
    with _directory(bundle, "bundle") as folder:
        names = _names(folder, "bundle")
        if not set(names) <= set(BUNDLE_FILES):
            raise RefusedError("bundle: unexpected entry")
        files = {name: _read(folder, name, name) for name in names}
    for name in BUNDLE_FILES:
        if name not in files:
            raise IncompleteError(f"{name}: missing file")
    return files


def verify_heldout_bundle(bundle_dir: Path, problems: Path = PROBLEMS) -> Verification:
    """Judge a bundle against splits derived again from the repository packs.

    ``INCOMPLETE`` means the bundle or one of its files is missing. Any broken rule is
    ``REFUSED``, including pack drift. ``AccessError`` is raised when a filesystem error
    prevents a verdict.
    """
    try:
        files = _read_bundle(bundle_dir)
        manifest = check_bundle(files, load_gym_tasks(problems))
    except RefusedError as exc:
        return Verification("REFUSED", str(exc))
    except IncompleteError as exc:
        return Verification("INCOMPLETE", str(exc))
    return Verification(
        "VERIFIED",
        "bundle matches the pinned packs",
        manifest["sha256"],
        {name: entry["rows"] for name, entry in manifest["splits"].items()},
    )
