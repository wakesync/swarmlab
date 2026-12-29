"""How a Witness reads verifier output, shared by the signing daemon and the coordinator."""

from __future__ import annotations

import json
import math
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from .fp2 import FP2_IDS, fp2_extract_timing_samples, fp2_invalid_output
from .models import HOSTILE_REJECTION, WitnessOutcome

HOSTILE_FLAG = "--swarmlab-hostile-v1"
HOSTILE_ACCEPTANCE = "SWARMLAB-HOSTILE-V1 ACCEPT\n"


def _canonical_argv(text: str) -> list[str]:
    argv = shlex.split(text)
    return argv if shlex.join(argv) == text else []


# Admission is a guard against accidental wrappers, not a trust boundary. A
# launcher can be renamed; the operator must review and pin the actual judge.
_SHELL_NAMES = "sh bash rbash dash ash zsh ksh ksh93 mksh csh tcsh fish yash busybox"
_BUILTINS_AND_LAUNCHERS = (
    ". : [ alias bg bind break builtin caller cd command compgen complete compopt continue "
    "declare dirs disown echo enable eval exec exit export false fc fg getopts hash help "
    "history jobs kill let local logout mapfile popd printf pushd pwd read readarray "
    "readonly return set shift shopt source suspend test times trap true type typeset "
    "ulimit umask unalias unset wait env timeout nice nohup setsid time stdbuf ionice "
    "chroot sudo su runuser xargs parallel taskset watch unshare flock chronic "
    "coproc if then else elif fi case esac for select while until do done in function "
    "gtimeout gnice genv toybox"
)
_SHELLS = frozenset(_SHELL_NAMES.split())
_WRAPPERS = frozenset(_BUILTINS_AND_LAUNCHERS.split())


def declared_hostile_command(command: Sequence[str] | str) -> bool:
    """Require an explicit checker protocol, not a shell program or a legacy stub.

    This checks the invocation, not the trustworthiness of the operator's checker.
    Fleet wraps one canonical command in bash -c; a policy can use direct argv.
    """
    try:
        argv = _canonical_argv(command) if isinstance(command, str) else list(command)
        if len(argv) == 3 and argv[:2] == ["bash", "-c"]:
            argv = _canonical_argv(argv[2])
    except ValueError:
        return False
    return (
        len(argv) >= 2
        and argv[-1] == HOSTILE_FLAG
        and all(arg and "\x00" not in arg and "\n" not in arg and "\r" not in arg for arg in argv)
        and "=" not in argv[0]
        and argv[0].rsplit("/", 1)[-1] not in _WRAPPERS
        and all(arg.rsplit("/", 1)[-1] not in _SHELLS for arg in argv)
    )


def require_hostile_command(command: Sequence[str] | str, index: int) -> None:
    if not declared_hostile_command(command):
        raise ValueError(
            f"hostile command #{index} requires {HOSTILE_FLAG} and a trusted verdict checker; "
            "a stub or legacy nonzero exit is not proof"
        )


def hostile_observation(
    command: Sequence[str] | str,
    stdout: str,
    *,
    stderr: str | None,
    exit_code: int,
    timed_out: bool,
    truncated: bool,
    clean: bool,
) -> Literal["proven", "accepted", "inconclusive"]:
    """Only a complete, exact verdict from the trusted judge counts in either direction."""
    if not clean or timed_out or truncated or stderr != "" or not declared_hostile_command(command):
        return "inconclusive"
    if exit_code == 42 and stdout == HOSTILE_REJECTION:
        return "proven"
    if exit_code == 0 and stdout == HOSTILE_ACCEPTANCE:
        return "accepted"
    return "inconclusive"


@dataclass(frozen=True)
class WitnessObservation:
    """The claims about one replay that a Witness is willing to sign."""

    outcome: WitnessOutcome
    metric_value: float | None = None
    metrics: dict[str, float] = field(default_factory=dict[str, float])
    timing_samples_s: tuple[float, ...] | None = None
    warmup_samples_s: tuple[float, ...] | None = None


def parse_stdout_metrics(stdout: str) -> dict[str, float]:
    """Finite numeric fields of the single JSON object in ``stdout``, else ``ValueError``."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    obj: object = json.loads(stdout, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected metrics object")
    metrics: dict[str, float] = {}
    for key, value in cast(dict[str, object], obj).items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        try:
            number = float(value)
        except OverflowError:
            continue
        if math.isfinite(number):
            key.encode("utf-8")  # A lone surrogate can be neither signed nor stored.
            metrics[key] = number
    return metrics


def observe_verifier_output(
    stdout: str,
    *,
    exit_code: int,
    timed_out: bool,
    command: Sequence[str] | str,
    problem_id: str | None,
    metric_key: str | None,
    parse_mode: Literal["json_stdout", "exit_code"] | None,
    hostile: bool = False,
    stderr: str | None = None,
    hostile_set_sha256: str | None = None,
    firecracker_rc: int | None = None,
) -> WitnessObservation:
    """Judge one replay. Only a clean exit with valid output is ever a ``pass``.

    The portable signature does not retain the envelope exit code. Sign a distinct
    outcome only for a proven mutant rejection; generic failure is never proof.
    """
    if timed_out:
        return WitnessObservation("timeout")
    if hostile:
        # The guest signals either cut on stderr; a record needs empty stderr.
        if (
            hostile_set_sha256
            and hostile_observation(
                command,
                stdout,
                stderr=stderr,
                exit_code=exit_code,
                timed_out=timed_out,
                truncated=False,
                clean=firecracker_rc == 0,
            )
            == "proven"
        ):
            return WitnessObservation("hostile_rejected_v1")
        return WitnessObservation("pass" if exit_code == 0 else "fail")
    if exit_code != 0:
        return WitnessObservation("fail", 0.0 if parse_mode == "exit_code" else None)
    timing: tuple[float, ...] | None = None
    warmup: tuple[float, ...] | None = None
    if problem_id in FP2_IDS:
        if fp2_invalid_output(problem_id, stdout, command=command):
            return WitnessObservation("fail")
        timing, warmup = fp2_extract_timing_samples(stdout)
    if parse_mode == "exit_code":
        metrics = {} if metric_key is None else {metric_key: 1.0}
        return WitnessObservation("pass", 1.0, metrics, timing, warmup)
    if metric_key is None:
        return WitnessObservation("pass", None, {}, timing, warmup)
    try:
        metrics = parse_stdout_metrics(stdout)
    except (ValueError, RecursionError):
        return WitnessObservation("fail")
    if metric_key not in metrics:
        return WitnessObservation("fail")
    return WitnessObservation("pass", metrics[metric_key], metrics, timing, warmup)
