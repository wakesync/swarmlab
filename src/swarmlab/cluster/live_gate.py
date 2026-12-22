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
        policy = self.anti_vacuity
        needs_fp2_mirror = problem.problem_id in FP2_RUST_MIRROR_IDS
        if policy is None and not needs_fp2_mirror and not require_pin:
            return
        declared_dafny = any(
            p.rstrip("/").casefold().endswith((".dfy", "*")) for p in problem.allowed_paths
        )
        try:
            _patched_index_files(
                self.mirror or Path(problem.repo_url),
                problem.base_sha,
                None,
                preflight=True,
                skip_if_no_dafny=policy is None
                or (not policy.required_ensures and not declared_dafny),
                pin_only=policy is None
                or (not policy.required_ensures and not policy.forbid_dafny_cheats),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise TransientPreflightError("gate preflight temporarily unavailable") from exc
        except ValueError as exc:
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
            return GateDecision(ok=False, verdict=Verdict.ERROR, reason=str(exc))

    def _inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        guard = inspect_unified_diff(
            patch_diff,
            problem.allowed_paths,
            problem.frozen_paths,
            self.max_patch_bytes,
            verifier_targets=verifier_command_targets(problem),
        )
        if guard.reason == PATH_TOO_LONG and problem.problem_id in FP2_RUST_MIRROR_IDS:
            return GateDecision(
                ok=False, verdict=Verdict.ERROR, reason="FP2 gate: " + PATH_TOO_LONG
            )
        if not guard.ok:
            return GateDecision(
                ok=False,
                verdict=Verdict.REJECTED_HOSTILE,
                reason="patch guard: " + (guard.reason or "rejected"),
                touched_paths=guard.touched_paths,
            )
        if problem.problem_id in FP2_IDS:
            if inline_tests_changed(problem.problem_id, patch_diff):
                return GateDecision(
                    ok=False,
                    verdict=Verdict.REJECTED_HOSTILE,
                    reason="protected inline tests",
                    touched_paths=guard.touched_paths,
                )
            policy = AntiVacuityConfig(forbid_dafny_cheats=False, fp2_problem=problem.problem_id)
            report = check_static_anti_vacuity(patch_diff, policy)
            if not report.ok:
                return GateDecision(
                    ok=False,
                    verdict=Verdict.REJECTED_VACUOUS,
                    reason=scrub_credentials(report.diagnostics),
                    touched_paths=guard.touched_paths,
                )
            if problem.problem_id in FP2_RUST_MIRROR_IDS and any(
                p.endswith(".rs") for p in guard.touched_paths
            ):
                try:
                    _patched_index_files(
                        self.mirror or Path(problem.repo_url),
                        problem.base_sha,
                        patch_diff,
                        protected=guard.touched_paths,
                        rust_problem=problem.problem_id,
                    )
                except _PatchApplyViolation:
                    return GateDecision(
                        ok=False,
                        verdict=Verdict.REJECTED_HOSTILE,
                        reason="FP2 gate: patch does not apply to pinned base",
                        touched_paths=guard.touched_paths,
                    )
                except _RustPolicyViolation:
                    return GateDecision(
                        ok=False,
                        verdict=Verdict.REJECTED_VACUOUS,
                        reason="FP2 Rust policy violation in post-patch source",
                        touched_paths=guard.touched_paths,
                    )
                except _ProtectedTestViolation:
                    return GateDecision(
                        ok=False,
                        verdict=Verdict.REJECTED_HOSTILE,
                        reason="cannot preserve pinned inline tests",
                        touched_paths=guard.touched_paths,
                    )
                except _PathTooLong as exc:
                    return GateDecision(
                        ok=False,
                        verdict=Verdict.ERROR,
                        reason=f"FP2 gate: {exc}",
                        touched_paths=guard.touched_paths,
                    )
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    return GateDecision(
                        ok=False,
                        verdict=Verdict.ERROR,
                        reason=f"FP2 gate: could not reconstruct pinned workspace ({type(exc).__name__}); "
                        "check --gate-mirror",
                        touched_paths=guard.touched_paths,
                    )
        if self.anti_vacuity is not None:
            report = check_static_anti_vacuity(patch_diff, self.anti_vacuity)
            if report.ok and (
                self.anti_vacuity.required_ensures or self.anti_vacuity.forbid_dafny_cheats
            ):
                repo = self.mirror or Path(problem.repo_url)
                touches_dafny = any(path.lower().endswith(".dfy") for path in guard.touched_paths)
                try:
                    # Frozen sources can also invalidate the pinned workspace.
                    base = _patched_index_files(
                        repo,
                        problem.base_sha,
                        None,
                        skip_if_no_dafny=not self.anti_vacuity.required_ensures
                        and not touches_dafny,
                    )
                    if not check_workspace_anti_vacuity(base, self.anti_vacuity).ok:
                        return GateDecision(
                            ok=False,
                            verdict=Verdict.ERROR,
                            reason="anti-vacuity: invalid pinned base workspace",
                            touched_paths=guard.touched_paths,
                        )
                    if touches_dafny or self.anti_vacuity.required_ensures:
                        files = _patched_index_files(repo, problem.base_sha, patch_diff)
                        report = check_workspace_anti_vacuity(files, self.anti_vacuity)
                except (OSError, ValueError, subprocess.SubprocessError):
                    return GateDecision(
                        ok=False,
                        verdict=Verdict.ERROR,
                        reason="anti-vacuity: could not reconstruct pinned workspace",
                        touched_paths=guard.touched_paths,
                    )
            if not report.ok:
                return GateDecision(
                    ok=False,
                    verdict=Verdict.REJECTED_VACUOUS,
                    reason="anti-vacuity: " + scrub_credentials(report.diagnostics),
                    touched_paths=guard.touched_paths,
                )
        return GateDecision(ok=True, touched_paths=guard.touched_paths)

    def check_verifier_output(self, stdout: str) -> str | None:
        if self.anti_vacuity is None or not self.anti_vacuity.expected_targets:
            return None
        ok, reasons = evaluate_expected_targets(
            self.anti_vacuity.expected_targets, parse_target_verdicts(stdout)
        )
        return None if ok else "; ".join(reasons)
