"""Offline static checks only. No checkout, patch application or Witness execution."""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.secret_guard import detect_credential
from swarmlab.mcp import board_signer as boards
from swarmlab.mcp import prescreen
from swarmlab.mcp.join_cli import KNOWN_REPO_HELD_OUT_PROBLEM_IDS
from swarmlab.mcp.models import ContributorId, LeaseId, Limits, Nonce
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig, check_static_anti_vacuity
from swarmlab.sandbox.patch_guard import inspect_unified_diff

_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


@contextmanager
def _parent(path: Path) -> Generator[int]:
    if not path.name or ".." in path.parts:
        raise OSError("invalid path")
    fd = os.open(path.anchor or ".", _FLAGS | os.O_DIRECTORY)
    try:
        for part in path.parent.parts:
            if part != path.anchor:
                child = os.open(part, _FLAGS | os.O_DIRECTORY, dir_fd=fd)
                os.close(fd)
                fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path, limit: int) -> bytes:
    with (
        _parent(path) as parent,
        os.fdopen(os.open(path.name, _FLAGS, dir_fd=parent), "rb") as stream,
    ):
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError("regular file required")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("input too large")
        return data


@dataclass(frozen=True)
class Finding:
    code: str
    action: str


@dataclass(frozen=True)
class Report:
    verdict: str
    items: tuple[Finding, ...]
    patch_sha256: str | None = None
    commitment_sha256: str | None = None
    board_verified: bool = False

    @property
    def exit_code(self) -> int:
        return {"READY_TO_SUBMIT": 0, "BLOCKED": 1, "INCOMPLETE": 2}[self.verdict]

    def markdown(self) -> str:
        lines = [
            f"# Arena: {self.verdict}",
            "",
            "Static checks only. Confirm path rules and run the public verifier before submitting.",
            "- [x] Signed public board checked"
            if self.board_verified
            else "- [ ] Confirm the public board and base pin",
        ]
        lines.extend(f"- [ ] {item.action}" for item in self.items)
        if self.patch_sha256:
            lines.append(f"Patch SHA-256: `{self.patch_sha256}`")
        if self.commitment_sha256:
            lines.append(f"Commitment SHA-256: `{self.commitment_sha256}`")
        return "\n".join(lines) + "\n"

    def write(self, out: Path) -> None:
        # Keep the destination anchored to the opened directory across publication.
        with _parent(out) as parent:
            root = Path(f"/proc/self/fd/{parent}")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staging = Path(tmp) / "report"
                staging.mkdir(mode=0o700)
                for name, text in [
                    ("report.json", json.dumps(asdict(self), indent=2) + "\n"),
                    ("checklist.md", self.markdown()),
                ]:
                    with (staging / name).open("x", encoding="utf-8") as stream:
                        stream.write(text)
                atomic_place_new(staging, root / out.name)


def _check_board(path: Path, key: str, problem: str, base: str | None) -> None:
    text = _read(path, boards.MAX_SNAPSHOT_BYTES).decode()
    raw = boards.loads_strict(text)

    # Bound nesting before schema validation, including unknown fields.
    def bound(value: object, depth: int) -> None:
        if depth > 20:
            raise ValueError("depth")
        if isinstance(value, dict):
            for item in cast(dict[str, object], value).values():
                bound(item, depth + 1)
        elif isinstance(value, list):
            for child in cast(list[object], value):
                bound(child, depth + 1)

    bound(raw, 0)
    snapshot = boards.SignedArenaSnapshot.model_validate_json(text, strict=True)
    # The pinned board is the sole trust root. These are board-endorsed
    # receipt keys and dynamic pins, not independent Witness trust anchors.
    keys: set[str] = set()
    pins: set[boards.ProblemPin] = set()
    for entry in snapshot.entries:
        r = entry.receipt
        keys.add(r.signer_pubkey_hex or "")
        pins.add(
            boards.ProblemPin(
                problem_id=r.problem_id,
                direction=entry.direction,
                command_sha256=r.command_sha256 or "",
                base_sha=r.replayed_from_base_sha or "",
            )
        )
    boards.check_signed_snapshot(
        text, public_key_hex=key, trusted_witness_pubkeys=keys, problem_pins=pins
    )
    if not any(p.problem_id == problem and (base is None or p.base_sha == base) for p in pins):
        raise ValueError("missing pin")


def diagnose_submission(
    patch: Path,
    problem_id: str,
    *,
    board: Path | None = None,
    board_pubkey: str | None = None,
    base_sha: str | None = None,
    allowed_paths: Sequence[str] | None = None,
    frozen_paths: Sequence[str] = (),
    max_patch_bytes: int = Limits().max_patch_bytes,
    salt: str | None = None,
    lease_id: str | None = None,
    contributor_id: str | None = None,
) -> Report:
    """Check supplied policy only. An omitted allowlist permits any guard-safe path."""
    if not 1 <= max_patch_bytes <= 1_048_576:
        raise ValueError("invalid size limit")
    try:
        text = prescreen.canonical_patch(_read(patch, max_patch_bytes).decode())
    except ValueError:
        return Report("BLOCKED", (Finding("patch", "Provide a smaller UTF-8 unified diff."),))
    added = "\n".join(line[1:] for line in text.split("\n") if line.startswith("+"))
    if detect_credential(text) or detect_credential(added):
        return Report(
            "BLOCKED", (Finding("credential", "Remove credentials and rotate exposed keys."),)
        )
    errors: list[Finding] = []
    missing: list[Finding] = []
    guard = inspect_unified_diff(
        text,
        ("*",) if allowed_paths is None else tuple(allowed_paths),
        tuple(frozen_paths),
        max_bytes=max_patch_bytes,
    )
    if guard.reason == "frozen path":
        errors.append(Finding("frozen", "Revert changes to frozen files."))
    elif guard.reason == "outside allowed paths":
        errors.append(Finding("scope", "Limit changes to the published allowed paths."))
    elif (
        not guard.ok
        or "\0" in text
        or re.search(r"^(?:new|old|deleted)(?: file)? mode ", text, re.M)
    ):
        errors.append(
            Finding(
                "guard",
                "Use a bounded text diff on allowed, non-frozen files without mode changes or renames.",
            )
        )
    else:
        policy = AntiVacuityConfig(
            fp2_problem=problem_id if problem_id.startswith("fp2-") else None
        )
        if not check_static_anti_vacuity(text, policy).ok or re.search(
            r"\b(?:unsafe|transmute|unimplemented|todo|include(?:_str|_bytes)?\s*!|asm\s*!|"
            r"subprocess|__import__|eval|exec|breakpoint|ctypes|pytest\s*\.\s*(?:skip|xfail)|"
            r"os\s*\.\s*(?:system|popen)|std\s*::\s*(?:process|net|fs))(?!\w)",
            added,
        ):
            errors.append(
                Finding(
                    "static",
                    "Remove unsafe code, command execution, proof shortcuts and test bypasses.",
                )
            )
    try:
        boards.assert_public(problem_id)
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}", problem_id)
            or problem_id.lower().split(":")[-1] in KNOWN_REPO_HELD_OUT_PROBLEM_IDS
        ):
            raise ValueError
    except ValueError:
        errors.append(Finding("problem", "Choose a public Open Arena problem."))
    verified = False
    if board is not None and board_pubkey is not None:
        try:
            _check_board(board, board_pubkey, problem_id, base_sha)
            verified = True
        except (ValueError, TypeError, OverflowError, RecursionError):
            errors.append(
                Finding(
                    "board",
                    "Check the signed public snapshot, pinned key, problem and base commit.",
                )
            )
    elif board is not None or board_pubkey is not None or base_sha is not None:
        missing.append(Finding("board", "Supply both a board and its pinned public key."))
    commitment = None
    if any(v is not None for v in (salt, lease_id, contributor_id)):
        if salt is None or lease_id is None or contributor_id is None:
            missing.append(Finding("commit", "Supply nonce, lease ID and contributor ID together."))
        else:
            try:
                TypeAdapter(Nonce).validate_python(salt)
                TypeAdapter(LeaseId).validate_python(lease_id)
                TypeAdapter(ContributorId).validate_python(contributor_id)
                commitment = prescreen.commit_hash(text, salt, lease_id, contributor_id)
            except ValueError:
                errors.append(
                    Finding(
                        "commit", "Use valid MCP identifiers and a 32-128 character URL-safe nonce."
                    )
                )
    verdict = "BLOCKED" if errors else "INCOMPLETE" if missing else "READY_TO_SUBMIT"
    return Report(
        verdict, tuple(errors + missing), prescreen.patch_sha256(text), commitment, verified
    )
