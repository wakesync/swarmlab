#!/usr/bin/env python3
"""Fail-closed verifier wrapper for eigenlabs/consensus-fast.

Stdlib only, so it runs in a Witness guest without SwarmLab installed. It decides
nothing about proofs itself. The authority is the pinned upstream harness: the Lean
kernel replay plus the axiom audit certify the protocol, and only then does the
pinned simulator measure it. This wrapper:

1. checks that every file outside ``submission/`` is byte-identical to the pinned
   commit, in the candidate checkout and in the baked harness checkout;
2. reads ``submission/`` once, refuses links and unexpected files, and stages a
   private copy of exactly those bytes;
3. runs the baked harness on that copy with ``--submission``, as upstream's hosted
   workflow does. The harness is not copied: upstream records the absolute path of
   its checked dependencies and refuses to grade from any other path;
4. accepts a score only if the proof report, the simulation report, the score file
   and the runner's stdout agree, are bound to the staged bytes, and the score
   equals the one recomputed from all 84 reported execution latencies.

Local runs use upstream's public development seeds. The hosted leaderboard uses
secret seeds, so the two scores of one submission need not be equal.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from itertools import combinations
from pathlib import Path
from typing import IO, cast

UPSTREAM_COMMIT = "4324f3d69b5fc155594e0782e3b9340a6e58491a"
# Upstream's own digests of its contract and scoring profile (scripts/common.py).
CONTRACT_SHA256 = "2336a2cfaec24a761811c8dba7a15cab938eb6fc2e9626ab5db64cae9bc2115a"
PROFILE_SHA256 = "00f78d2bc36cba63daad2c9ac53cce0a10294703ddf717584c22916fbd319a20"
# Every file of the pinned commit outside submission/, hashed with tree_digest().
FROZEN_TREE_SHA256 = "2097c50862b8ad66274ba009ac8dc143fd024f90a392d999b49005d669264027"

PROFILE_ID = "consensus-fast-dev-v5"
METRIC = "commit_last_from_input"
AGGREGATION = "behaviour_weighted_mean_of_worst_decoy"
MODE = "dev"
SEEDS = "public"
# (behaviour, weight in percent). Each has one scenario named "<behaviour>-n7".
BEHAVIOURS = (("honest-behaving", 40), ("crash", 20), ("withhold", 20), ("split-brain", 20))
DECOYS = [list(pair) for pair in combinations(range(7), 2)]
FLOOR_NS = 50_010_000
MAX_SCORE = 2**53 - 1

DEFAULT_BAKED_REPO = Path("/srv/consensus-fast")
# Upstream allows 3,900 s for verification and 8,100 s for simulation.
HARNESS_TIMEOUT_SECONDS = 12_600.0
# After SIGINT the harness removes up to eight containers, 15 s each.
STOP_GRACE_SECONDS = 150.0

MAX_ENTRIES = 1_000
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_SUBMISSION_BYTES = 32 * 1024 * 1024
MAX_REPORT_BYTES = 1024 * 1024
# How much of the end of each output stream an error message quotes.
DIAGNOSTIC_BYTES = 2_000
# Paths that upstream setup and grading generate. All are in upstream's .gitignore,
# except .git itself. Nothing in them is read from a candidate checkout.
GENERATED = frozenset(
    {".git", ".lake", ".cache", ".work", "results", "simulator/src/build", "scripts/score.json"}
)
# Upstream writes these at fixed paths. All are inside GENERATED.
REPORT_FILES = (
    "results/verification.json",
    "results/simulation.json",
    "results/evaluation.json",
    "scripts/score.json",
)
CHILD_ENV = ("PATH", "HOME", "ELAN_HOME", "DOCKER_HOST", "LANG")

SUBMISSION_FILE = re.compile(
    r"Solution\.lean|ConsensusCandidate/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*\.lean"
)
REQUIRED_FILES = ("Solution.lean", "ConsensusCandidate/Protocol.lean")
# A coarse early filter, NOT a soundness check. It reads raw text, so a listed word is
# refused in comments and strings too, and no comment or string trick can hide one.
# `native_decide` is left to upstream's source policy and axiom audit because the
# pinned submission mentions it in a comment.
FORBIDDEN_TEXT = re.compile(
    r"\b(?:sorry\w*|admit|axiom|opaque|implemented_by|extern|csimp|initialize|"
    r"skipKernelTC|trustCompiler|ofReduceBool|ofReduceNat|"
    r"macro|macro_rules|elab|elab_rules|syntax|by_elab|run_\w+|unsafe\w*|builtin_\w+)\b"
    r"|#[A-Za-z_]"
)


class VerificationError(ValueError):
    """The candidate or a report was rejected."""


class HarnessUnavailable(VerificationError):
    """Upstream could not grade on this host. This says nothing about the candidate."""


def read_file(path: Path, max_bytes: int) -> bytes:
    """Read one regular file without following a link in its last component."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise VerificationError(f"not a regular file: {path.name}")
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise VerificationError(f"file exceeds {max_bytes} bytes: {path.name}")
    return data


def read_tree(root: Path, skip: frozenset[str] = frozenset()) -> dict[str, bytes]:
    """Read every file below root, keyed by relative path. Links and special files fail."""
    if root.is_symlink() or not root.is_dir():
        raise VerificationError(f"not a real directory: {root.name}")
    files: dict[str, bytes] = {}
    entries = total = 0
    pending = [""]
    while pending:
        prefix = pending.pop()
        with os.scandir(root / prefix) as directory:
            for entry in directory:
                name = prefix + entry.name
                if name in skip:
                    continue
                entries += 1
                if entries > MAX_ENTRIES:
                    raise VerificationError(f"more than {MAX_ENTRIES} entries in {root.name}")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(name + "/")
                elif entry.is_file(follow_symlinks=False):
                    files[name] = read_file(root / name, MAX_FILE_BYTES)
                    total += len(files[name])
                    if total > MAX_SUBMISSION_BYTES:
                        raise VerificationError(f"{root.name} exceeds {MAX_SUBMISSION_BYTES} bytes")
                else:
                    raise VerificationError(f"link or special file: {name!r}")
    return files


def tree_digest(files: dict[str, bytes]) -> str:
    """Upstream's digest_paths(): length-prefixed names and contents in path order."""
    digest = hashlib.sha256()
    for name in sorted(files, key=lambda item: item.split("/")):
        for part in (name.encode(), files[name]):
            digest.update(len(part).to_bytes(8, "big") + part)
    return digest.hexdigest()


def check_frozen_tree(repo: Path, label: str) -> None:
    if tree_digest(read_tree(repo, GENERATED | {"submission"})) != FROZEN_TREE_SHA256:
        raise VerificationError(
            f"{label}: files outside submission/ differ from {UPSTREAM_COMMIT[:12]}"
        )


def check_submission(files: dict[str, bytes]) -> None:
    """Check layout and coarse text rules. The Lean kernel and axiom audit decide soundness."""
    for required in REQUIRED_FILES:
        if required not in files:
            raise VerificationError(f"missing submission/{required}")
    for name, data in sorted(files.items()):
        if not SUBMISSION_FILE.fullmatch(name):
            raise VerificationError(f"unexpected file in submission/: {name!r}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise VerificationError(f"submission/{name}: not UTF-8") from error
        match = FORBIDDEN_TEXT.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            raise VerificationError(f"submission/{name}:{line}: forbidden text {match[0]!r}")


def module_names(files: dict[str, bytes]) -> list[str]:
    return sorted(name.removesuffix(".lean").replace("/", ".") for name in files)


def parse_object(raw: bytes, label: str) -> dict[str, object]:
    """Parse exactly one JSON object, refusing duplicate keys and NaN or Infinity."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    def refuse(token: str) -> object:
        raise ValueError(f"non-finite number {token}")

    try:
        value: object = json.loads(raw, object_pairs_hook=unique, parse_constant=refuse)
    except (ValueError, RecursionError) as error:
        raise VerificationError(f"{label}: malformed JSON: {error}") from error
    if not isinstance(value, dict):
        raise VerificationError(f"{label}: expected a JSON object")
    return cast(dict[str, object], value)


def child_object(parent: dict[str, object], key: str, label: str) -> dict[str, object]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise VerificationError(f"{label}: missing object {key}")
    return cast(dict[str, object], value)


def require(report: dict[str, object], label: str, **expected: object) -> None:
    """Require exact values and exact JSON types: 1, 1.0 and true are all different.

    The order of object keys does not matter, at any depth.
    """
    for key, value in expected.items():
        if key not in report or (
            json.dumps(report[key], sort_keys=True) != json.dumps(value, sort_keys=True)
        ):
            raise VerificationError(f"{label}: unexpected {key}")


def nanoseconds(value: object, label: str) -> int:
    if type(value) is not int or not FLOOR_NS <= value <= MAX_SCORE:
        raise VerificationError(f"{label}: not an integer from {FLOOR_NS} to {MAX_SCORE}")
    return value


def scenario_worst(value: object, behaviour: str) -> int:
    """Check one scenario of the simulation report and return its worst latency."""
    label = f"simulation {behaviour}"
    if not isinstance(value, dict):
        raise VerificationError(f"{label}: expected an object")
    scenario = cast(dict[str, object], value)
    require(
        scenario,
        label,
        id=f"{behaviour}-n7",
        behaviour=behaviour,
        weight=1,
        decoys=DECOYS,
        floor_ns=FLOOR_NS,
    )
    latencies = scenario.get("latencies_ns")
    if not isinstance(latencies, list) or len(cast(list[object], latencies)) != len(DECOYS):
        raise VerificationError(f"{label}: expected {len(DECOYS)} latencies")
    worst = max(nanoseconds(item, label) for item in cast(list[object], latencies))
    require(scenario, label, worst_ns=worst)
    return worst


def validate_reports(
    evaluation: dict[str, object],
    verification: dict[str, object],
    simulation: dict[str, object],
    score_file: dict[str, object],
    *,
    submission_sha256: str,
    modules: list[str],
) -> dict[str, object]:
    """Cross-check the four outputs of one harness run and return the canonical result."""
    inputs = {"submission_sha256": submission_sha256, "contract_sha256": CONTRACT_SHA256}

    # Certification comes first. Without it no latency is looked at.
    require(
        verification,
        "verification",
        schema_version=1,
        stage="verification",
        status="verified",
        isolation="docker",
        extraction_method="replayed-kernel-codegen",
        **inputs,
    )
    replay = child_object(verification, "kernel_replay", "verification")
    require(replay, "kernel replay", schema_version=1, modules=modules)
    replayed = replay.get("replayed_declarations")
    if type(replayed) is not int or replayed <= 0:
        raise VerificationError("kernel replay: no declarations replayed")
    artifact = child_object(verification, "protocol_artifact", "verification").get("sha256")
    if not isinstance(artifact, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact):
        raise VerificationError("verification: invalid artifact digest")

    inputs |= {"profile_sha256": PROFILE_SHA256, "artifact_sha256": artifact}
    scoring = {"metric": METRIC, "aggregation": AGGREGATION, "profile_compliant": True}
    require(
        simulation,
        "simulation",
        schema_version=1,
        stage="simulation",
        status="completed",
        isolation="confined",
        profile_status="ready",
        seeds=SEEDS,
        latency_floor_ns=FLOOR_NS,
        **scoring,
        **inputs,
    )
    scenarios = simulation.get("scenarios")
    if not isinstance(scenarios, list) or len(cast(list[object], scenarios)) != len(BEHAVIOURS):
        raise VerificationError(f"simulation: expected {len(BEHAVIOURS)} scenarios")
    worst = {
        behaviour: scenario_worst(item, behaviour)
        for (behaviour, _), item in zip(BEHAVIOURS, cast(list[object], scenarios), strict=True)
    }
    # Exact integer arithmetic, rounded up once, as in upstream's evaluate.py.
    score = -(-sum(weight * worst[behaviour] for behaviour, weight in BEHAVIOURS) // 100)

    require(
        simulation,
        "simulation",
        latency_ns=nanoseconds(score, "score"),
        # Upstream reports each behaviour's mean as a fraction. With one scenario per
        # behaviour that is the worst latency over 1.
        behaviours=[
            {"id": name, "weight": weight, "numerator": worst[name], "denominator": 1}
            for name, weight in BEHAVIOURS
        ],
    )
    require(
        evaluation,
        "evaluation",
        schema_version=1,
        status="completed",
        mode=MODE,
        seeds=SEEDS,
        score=score,
        latency_floor_ns=FLOOR_NS,
        **inputs,
    )
    require(score_file, "score.json", score=score)
    metrics = child_object(score_file, "metrics", "score.json")
    require(
        metrics,
        "score.json metrics",
        verified=True,
        unit="ns",
        mode=MODE,
        profile_id=PROFILE_ID,
        seeds=SEEDS,
        **scoring,
        **inputs,
    )
    for label, report in (
        ("evaluation", evaluation),
        ("simulation", simulation),
        ("score.json metrics", metrics),
    ):
        if "seed_commitment" in report:
            raise VerificationError(f"{label}: public seeds with a key commitment")

    # Host times and the artifact digest vary between hosts, so they are left out.
    return {
        "contract_sha256": CONTRACT_SHA256,
        "direction": "minimize",
        "ok": True,
        "profile_id": PROFILE_ID,
        "profile_sha256": PROFILE_SHA256,
        "score": score,
        "seeds": SEEDS,
        "submission_sha256": submission_sha256,
        "unit": "ns",
        "upstream_commit": UPSTREAM_COMMIT,
        **{f"worst_{name.replace('-', '_')}_ns": value for name, value in worst.items()},
    }


class Drain(threading.Thread):
    """Read one harness pipe to its end while keeping a bounded part of it.

    It goes on reading after the limit, and while the harness is being stopped, so a full
    pipe can never block the harness's own cleanup.
    """

    def __init__(self, stream: IO[bytes], keep: int) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._keep = keep
        self.head = bytearray()
        self.tail = b""
        self.total = 0
        self.start()

    def run(self) -> None:
        with self._stream:
            while chunk := os.read(self._stream.fileno(), 65_536):
                self.head += chunk[: self._keep - len(self.head)]
                self.tail = (self.tail + chunk)[-DIAGNOSTIC_BYTES:]
                self.total += len(chunk)

    def diagnostic(self, label: str) -> str:
        text = self.tail.decode(errors="replace").strip()
        if self.total > DIAGNOSTIC_BYTES:
            label += f" (truncated, last {DIAGNOSTIC_BYTES} of {self.total} bytes)"
        return f"{label}: {text}"


def stop(process: subprocess.Popen[bytes]) -> None:
    """Interrupt the harness so that it removes its containers, then kill what is left.

    Upstream starts each stage in a new session, so killing the harness's process group
    does not reach them. SIGINT makes Python run the harness's own cleanup; SIGTERM
    would end it without any.
    """
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_harness(baked: Path, candidate: Path, stage: Path) -> dict[str, object]:
    """Run the pinned harness on the staged submission and return its stdout report."""
    environment = {key: os.environ[key] for key in CHILD_ENV if os.environ.get(key)}
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "scripts/run.py", "--mode", MODE]
    command += ["--submission", str(candidate), "--work", str(stage / "run")]
    deadline = time.monotonic() + HARNESS_TIMEOUT_SECONDS
    process = subprocess.Popen(
        command,
        cwd=baked,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert process.stdout is not None and process.stderr is not None
        stdout = Drain(process.stdout, MAX_REPORT_BYTES)
        stderr = Drain(process.stderr, 0)
        # Wait for the process, not for its pipes: it can close them and keep running.
        while process.poll() is None and stdout.total <= MAX_REPORT_BYTES:
            if time.monotonic() >= deadline:
                raise VerificationError("harness exceeded its time limit")
            time.sleep(0.05)
    finally:
        stop(process)
    # What the harness wrote is already in the pipes, so this only waits if some other
    # process still holds one open.
    for drain in (stdout, stderr):
        drain.join(timeout=5)
    if stdout.total > MAX_REPORT_BYTES:
        raise VerificationError(f"harness stdout exceeds {MAX_REPORT_BYTES} bytes")
    if process.returncode:
        kind = HarnessUnavailable if process.returncode == 3 else VerificationError
        raise kind(
            f"harness exited {process.returncode}\n"
            f"{stdout.diagnostic('stdout')}\n{stderr.diagnostic('stderr')}"
        )
    if stdout.is_alive():
        raise VerificationError("harness exited but its stdout is still open")
    return parse_object(bytes(stdout.head), "harness stdout")


def verify(repo: Path, baked: Path) -> dict[str, object]:
    check_frozen_tree(repo, "candidate checkout")
    files = read_tree(repo / "submission")
    check_submission(files)
    check_frozen_tree(baked, "baked harness")

    work = baked / ".work"
    work.mkdir(exist_ok=True)
    with (
        (work / "swarmlab.lock").open("w") as lock,
        tempfile.TemporaryDirectory(
            prefix="swarmlab-", dir=work, ignore_cleanup_errors=True
        ) as temporary,
    ):
        # Upstream writes its reports to fixed paths in the checkout, so runs cannot overlap.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise HarnessUnavailable("another run is using the baked harness") from error
        # A run that writes no reports must not be scored on those of an earlier run.
        for name in REPORT_FILES:
            (baked / name).unlink(missing_ok=True)
        stage = Path(temporary)
        candidate = stage / "candidate"
        for name, data in files.items():
            target = candidate / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        evaluation = run_harness(baked, candidate, stage)
        verification = parse_object(
            read_file(baked / "results/verification.json", MAX_REPORT_BYTES), "verification.json"
        )
        simulation = parse_object(
            read_file(baked / "results/simulation.json", MAX_REPORT_BYTES), "simulation.json"
        )
        score_file = parse_object(
            read_file(baked / "scripts/score.json", MAX_REPORT_BYTES), "score.json"
        )
    # The harness must still be the pinned one after candidate code has run.
    check_frozen_tree(baked, "baked harness after the run")
    return validate_reports(
        evaluation,
        verification,
        simulation,
        score_file,
        submission_sha256=tree_digest(files),
        modules=module_names(files),
    )


def _terminate(signum: int, _frame: object) -> None:
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwarmLab verifier wrapper for consensus-fast")
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--baked-repo", type=Path, default=DEFAULT_BAKED_REPO)
    args = parser.parse_args(argv)
    # An ignored SIGINT would be inherited by the harness and disable stop().
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _terminate)
    try:
        result = verify(args.repo.resolve(), args.baked_repo.resolve())
    except HarnessUnavailable as error:
        sys.stderr.write(f"yukon-consensus-fast unavailable: {error}\n")
        return 3
    except (OSError, ValueError) as error:
        sys.stderr.write(f"yukon-consensus-fast rejected: {error}\n")
        return 1
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
