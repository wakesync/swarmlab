"""Concrete :class:`~swarmlab.harness.live_agent.SubmissionGate` for live cluster agents.

The live agent (Layer 1B) cannot import the sandbox layer, so this Layer 2
module binds the real ``patch_guard`` and Surface B/C ``anti_vacuity`` checks
into the gate protocol the agent and the RLVR environment server require.

Gate order matches the local Witness:

1. ``inspect_unified_diff`` against ``allowed_paths``, ``frozen_paths`` and the
   verifier command targets. Any violation is ``REJECTED_HOSTILE``.
2. Static checks on the diff and workspace checks on the patched Git index
   when a policy is configured. Any violation is ``REJECTED_VACUOUS``.

Both run before the patch is sent to ``POST /v1/verify``. After a passing
verifier run, :meth:`PatchGuardGate.check_verifier_output` enforces expected
target verdicts and the agent replays each Surface C hostile command on a fresh
Witness microVM.
"""

from __future__ import annotations

import os
import re
import shlex
import stat
import subprocess
import tempfile
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

from swarmlab.contracts import ProblemSpec, Verdict
from swarmlab.contracts.fp2 import FP2_CORE, FP2_FAST, FP2_IDS, FP2_INDEX
from swarmlab.core import live_gate as core
from swarmlab.harness.live_agent import GateDecision
from swarmlab.sandbox.anti_vacuity import (
    AntiVacuityConfig,
    check_static_anti_vacuity,
    check_workspace_anti_vacuity,
    evaluate_expected_targets,
    fast_policy_preserved,
    fp2_rust_policy_preserved,
    inline_tests_changed,
    parse_target_verdicts,
    rust_tests_preserved,
)
from swarmlab.sandbox.openswarm import scrub_credentials
from swarmlab.sandbox.patch_guard import PATH_TOO_LONG, inspect_unified_diff
from swarmlab.sandbox.scan import ScanError, bounded

__all__ = ["PatchGuardGate", "verifier_command_targets"]


def verifier_command_targets(problem: ProblemSpec) -> tuple[str, ...]:
    """Paths named by the verifier argv, frozen exactly like the local Witness does."""
    return tuple(os.path.normpath(arg.split("=", 1)[-1]) for arg in problem.verifier.command)


class TransientPreflightError(RuntimeError):
    """Mirror verification could not complete; retry without changing the task."""


class _PatchApplyViolation(Exception):
    pass


class _RustPolicyViolation(Exception):
    pass


class _ProtectedTestViolation(Exception):
    pass


class _MirrorError(ValueError):
    pass


class _PathTooLong(ValueError):
    pass


FP2_RUST_MIRROR_IDS = (FP2_INDEX, FP2_CORE, FP2_FAST)
# Git cannot look up a longer path (PATH_MAX), and no checkout can hold one.
_MAX_GIT_PATH = 4094


def _patched_index_files(
    repo: Path,
    base_sha: str,
    patch: str | None,
    *,
    preflight: bool = False,
    skip_if_no_dafny: bool = False,
    pin_only: bool = False,
    protected: tuple[str, ...] = (),
    rust_problem: str = "",
) -> dict[str, str]:
    """Apply a guarded diff in a disposable index, never in the source checkout.

    Read blobs directly, without following symlinks or running checkout filters.
    The coordinator needs a local mirror; never fetch a problem URL here.
    """
    try:
        mode = repo.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        raise _MirrorError("missing pinned mirror") from None
    if not stat.S_ISDIR(mode) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base_sha):
        raise _MirrorError("missing pinned mirror")
    # Checked before `git apply`, whose time is quadratic in the depth of a path.
    if any(len(name) > _MAX_GIT_PATH for name in protected):
        raise _PathTooLong(f"path too long for a checkout (over {_MAX_GIT_PATH} characters)")
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            "PATH": os.defpath,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_ALLOW_PROTOCOL": "file",
            "GIT_CEILING_DIRECTORIES": str(Path(tmp).parent),
        }

        def git(*args: str, data: bytes | None = None) -> bytes:
            try:
                return subprocess.run(
                    ("git", *args),
                    cwd=tmp,
                    env=env,
                    input=data,
                    capture_output=True,
                    check=True,
                    timeout=60,
                ).stdout
            except subprocess.CalledProcessError as exc:
                # Quiet verification returns 1 for a missing/non-commit object.
                # Clone also uses 128 for I/O failures, so require a repo diagnostic.
                stderr = exc.stderr or b""
                if (
                    args[0] == "rev-parse"
                    and exc.returncode == 1
                    and (not stderr or b"expected commit type" in stderr)
                ):
                    raise _MirrorError("unreadable pinned commit") from None
                if (
                    args[0] == "clone"
                    and exc.returncode == 128
                    and any(
                        line.startswith(
                            (
                                b"fatal: repository '" + args[-2].encode() + b"' does not exist",
                                b"fatal: not a git repository",
                                b"fatal: bad config line",
                                b"fatal: unsupported repository format",
                                b"fatal: Expected git repo version",
                                b"fatal: unknown repository extension",
                            )
                        )
                        for line in stderr.splitlines()
                    )
                ):
                    raise _MirrorError("invalid pinned mirror") from None
                raise

        git(
            "clone",
            "--local",
            "--shared",
            "--no-checkout",
            "--template=",
            "--",
            str(repo.resolve()),
            ".",
        )
        if (
            git("rev-parse", "--verify", "--quiet", base_sha + "^{commit}").strip()
            != base_sha.encode()
        ):
            raise _MirrorError("not a pinned commit")
        git("read-tree", base_sha)
        rust_names = [name for name in protected if name.endswith(".rs")]

        def rust_sources() -> dict[str, str]:
            """Indexed text of each protected Rust file, with a fixed number of Git calls.

            One lookup per file would reread the whole index for every file in the patch.
            """
            oids: dict[str, bytes] = {}
            for entry in git("ls-files", "--stage", "-z").split(b"\0")[:-1]:
                header, name = entry.split(b"\t", 1)
                oids[os.fsdecode(name)] = header.split()[1]
            indexed = sorted(oids)
            for name in rust_names:
                k = bisect_left(indexed, name + "/")
                if k < len(indexed) and indexed[k].startswith(name + "/"):
                    raise ValueError("protected path is a directory")
            present = [name for name in rust_names if name in oids]
            blobs = git("cat-file", "--batch", data=b"".join(oids[n] + b"\n" for n in present))
            sources: dict[str, str] = {}
            pos = 0
            for name in present:
                start = blobs.index(b"\n", pos) + 1
                _, kind, size = blobs[pos : start - 1].split()
                if kind != b"blob":
                    raise ValueError("protected path is not a file")
                pos = start + int(size) + 1
                sources[name] = blobs[start : pos - 1].decode("utf-8")
            return sources

        originals = rust_sources() if rust_names else {}
        if patch is not None:
            try:
                git("apply", "--cached", "--whitespace=nowarn", "-", data=patch.encode())
            except subprocess.CalledProcessError as exc:
                # Preserve the existing non-FP2 workspace reconstruction contract.
                if not rust_problem:
                    raise
                raise _PatchApplyViolation from exc
        if protected:
            patched = rust_sources() if rust_names else {}
            for name in rust_names:
                before, after = originals.get(name, ""), patched.get(name, "")
                policy_ok = fp2_rust_policy_preserved(rust_problem, name, before, after)
                if rust_problem == FP2_FAST:
                    if not fast_policy_preserved(name, before, after):
                        raise _RustPolicyViolation
                elif not rust_tests_preserved(before, after) and policy_ok:
                    raise _ProtectedTestViolation("protected test modified")
                if not policy_ok:
                    raise _RustPolicyViolation
            return {}
        entries = git("ls-files", "--stage", "-z").split(b"\0")[:-1]
        if pin_only or (skip_if_no_dafny and not any(e.lower().endswith(b".dfy") for e in entries)):
            return {}
        files: dict[str, str] = {}
        for entry in entries:
            header, name = entry.split(b"\t", 1)
            mode, oid, stage = header.split()
            if mode not in (b"100644", b"100755") or stage != b"0":
                raise ValueError(f"unsupported checkout mode {mode.decode()} (symlink/gitlink)")
            if not preflight and name.lower().endswith(b".dfy"):
                files[os.fsdecode(name)] = git("cat-file", "blob", oid.decode("ascii")).decode(
                    errors="replace"
                )
        return files


def _policy(policy: AntiVacuityConfig | None) -> str:
    if policy is None:
        return "none"
    if policy.required_ensures:
        return "ensures"
    return "baseOnly" if policy.forbid_dafny_cheats else "static"


_VERDICTS = {
    "hostile": Verdict.REJECTED_HOSTILE,
    "vacuous": Verdict.REJECTED_VACUOUS,
    "error": Verdict.ERROR,
}


@dataclass(frozen=True)
class PatchGuardGate:
    """Static patch guard plus optional anti-vacuity policy for one problem family."""

    anti_vacuity: AntiVacuityConfig | None = None
    max_patch_bytes: int = 1_048_576
    mirror: Path | None = None

    def preflight(self, problem: ProblemSpec, *, require_pin: bool = False) -> None:
        """Any anti-vacuity or FP2 Rust policy conservatively requires a local pinned mirror.

        Even when no Dafny reconstruction is expected, validate the pin before
        reserving rollout capacity. The env server may cache this availability
        check, never the patch-specific decision from inspect().
        """
        mode = core.preflight_mode(
            _policy(self.anti_vacuity),
            rust=problem.problem_id in FP2_RUST_MIRROR_IDS,
            force_pin=require_pin,
            declared=any(
                p.rstrip("/").casefold().endswith((".dfy", "*")) for p in problem.allowed_paths
            ),
        )
        if mode == "skip":
            return
        try:
            _patched_index_files(
                self.mirror or Path(problem.repo_url),
                problem.base_sha,
                None,
                preflight=True,
                skip_if_no_dafny=mode in ("pin", "optionalTree"),
                pin_only=mode in ("pin", "declaredPin"),
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            event = "io" if isinstance(exc, (OSError, subprocess.SubprocessError)) else "invalid"
            if core.transition(core.State("preflight", policy=mode), event).decision == "retry":
                raise TransientPreflightError("gate preflight temporarily unavailable") from exc
            raise ValueError(
                f"gate preflight: {exc}; supply --gate-mirror, --repo-path, or a local repo_url "
                f"containing {problem.base_sha}; Dafny reconstruction requires regular files only"
            ) from None

    @property
    def hostile_commands(self) -> tuple[str, ...]:
        if self.anti_vacuity is None:
            return ()
        return tuple(shlex.join(command) for command in self.anti_vacuity.hostile_commands)

    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        try:
            return bounded(self._inspect, problem, patch_diff)
        except ScanError as exc:
            return GateDecision(
                ok=False, verdict=_VERDICTS[core.rejection("scan")], reason=str(exc)
            )

    def _inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        guard = inspect_unified_diff(
            patch_diff,
            problem.allowed_paths,
            problem.frozen_paths,
            self.max_patch_bytes,
            verifier_targets=verifier_command_targets(problem),
        )
        paths = guard.touched_paths
        policy = self.anti_vacuity
        kind = _policy(policy)
        if kind == "ensures" or (
            kind == "baseOnly" and any(p.lower().endswith(".dfy") for p in paths)
        ):
            kind = "workspace"
        rust = problem.problem_id in FP2_RUST_MIRROR_IDS
        state = core.inspection(
            fp2=problem.problem_id in FP2_IDS,
            rust=rust,
            touches_rust=rust and any(p.endswith(".rs") for p in paths),
            policy=kind,
        )

        def incomplete() -> GateDecision:
            return GateDecision(
                ok=False,
                verdict=Verdict.ERROR,
                reason="incomplete patch inspection",
                touched_paths=paths,
            )

        def reject(event: str, reason: str, touched: tuple[str, ...] = paths) -> GateDecision:
            result = core.transition(state, event)
            if result.decision not in _VERDICTS:
                return incomplete()
            return GateDecision(
                ok=False, verdict=_VERDICTS[result.decision], reason=reason, touched_paths=touched
            )

        if guard.reason == PATH_TOO_LONG and rust:
            return reject("length", "FP2 gate: " + PATH_TOO_LONG, ())
        if not guard.ok:
            return reject("guardRejected", "patch guard: " + (guard.reason or "rejected"))
        state = core.transition(state, "ok")
        if state.phase == "inline":
            if inline_tests_changed(problem.problem_id, patch_diff):
                return reject("changed", "protected inline tests")
            state = core.transition(state, "ok")
        if state.phase == "builtin":
            builtin = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=problem.problem_id)
            report = check_static_anti_vacuity(patch_diff, builtin)
            if not report.ok:
                return reject("fpViolation", scrub_credentials(report.diagnostics))
            state = core.transition(state, "ok")
        if state.phase == "rust":
            try:
                _patched_index_files(
                    self.mirror or Path(problem.repo_url),
                    problem.base_sha,
                    patch_diff,
                    protected=paths,
                    rust_problem=problem.problem_id,
                )
            except _PatchApplyViolation:
                return reject("apply", "FP2 gate: patch does not apply to pinned base")
            except _RustPolicyViolation:
                return reject("rustViolation", "FP2 Rust policy violation in post-patch source")
            except _ProtectedTestViolation:
                return reject("protected", "cannot preserve pinned inline tests")
            except _PathTooLong as exc:
                return reject("longPath", f"FP2 gate: {exc}")
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                return reject(
                    "unreadable",
                    f"FP2 gate: could not reconstruct pinned workspace ({type(exc).__name__}); check --gate-mirror",
                )
            state = core.transition(state, "ok")
        if state.phase == "configured":
            assert policy is not None
            report = check_static_anti_vacuity(patch_diff, policy)
            if not report.ok:
                return reject(
                    "staticViolation", "anti-vacuity: " + scrub_credentials(report.diagnostics)
                )
            state = core.transition(state, "ok")
        if state.phase == "base":
            assert policy is not None
            repo = self.mirror or Path(problem.repo_url)
            try:
                base = _patched_index_files(
                    repo, problem.base_sha, None, skip_if_no_dafny=kind == "baseOnly"
                )
                if not check_workspace_anti_vacuity(base, policy).ok:
                    return reject("invalidBase", "anti-vacuity: invalid pinned base workspace")
                state = core.transition(state, "ok")
                if state.phase == "primary":
                    return GateDecision(ok=True, touched_paths=paths)
                if state.phase != "patched":
                    return incomplete()
                files = _patched_index_files(repo, problem.base_sha, patch_diff)
                report = check_workspace_anti_vacuity(files, policy)
            except (OSError, ValueError, subprocess.SubprocessError):
                return reject("unreadable", "anti-vacuity: could not reconstruct pinned workspace")
            if not report.ok:
                return reject("weakPatch", "anti-vacuity: " + scrub_credentials(report.diagnostics))
            state = core.transition(state, "ok")
        if state.phase != "primary":
            return incomplete()
        return GateDecision(ok=True, touched_paths=paths)

    def check_verifier_output(self, stdout: str) -> str | None:
        if self.anti_vacuity is None or not self.anti_vacuity.expected_targets:
            event, reasons = "absent", ()
        else:
            ok, reasons = evaluate_expected_targets(
                self.anti_vacuity.expected_targets, parse_target_verdicts(stdout)
            )
            event = "matched" if ok else "missing"
        result = core.transition(core.State("output"), event)
        return None if result.decision == "clear" else "; ".join(reasons)
