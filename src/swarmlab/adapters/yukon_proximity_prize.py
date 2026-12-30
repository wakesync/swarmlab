"""Offline Proximity Prize pack. No network, proof execution or submission.

Lean is unavailable on the build host. No SwarmLab writer at 0801e14 supplies
an authenticated result and axiom audit. Only decode archived evidence with
an independently trusted digest; never turn this diagnostic into a receipt.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox.patch_guard import PatchGuardResult, inspect_unified_diff

PACK_ID = "yukon-proximity-prize"
PINNED_WRAPPER_SHA256 = "4261ec9f520a608d7f51a65cf45295e0bd4fd8fd8a88f20bc4eb4e8e6fa8f4af"
PINNED_BASE_SHA = "99fd12caf99385d85932f4c3e3d5b7f77000be69"
REPO = "https://github.com/proximity-prize/proximity-prize"
LEAN_TOOLCHAIN = "leanprover/lean4:v4.36.0"
DEFAULT_TRACK = "binary-irs-reduction-threshold-lower"
PERMITTED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")
MAX_CENTIBITS = 12800  # Local acceptance cap, not upstream's scalar parser limit.
MAX_BYTES = 1 << 20


@dataclass(frozen=True)
class Track:
    name: str
    submission_dir: str
    challenge: str
    version: str
    theorem: str
    direction: MetricDirection
    domain_size: int
    target: str
    metric: str
    snapshot_best_bits: float
    snapshot_best_version: str

    @property
    def lower(self) -> bool:
        return self.direction == MetricDirection.MAXIMIZE

    @property
    def claim_file(self) -> str:
        return "radius.txt" if self.lower else "unsafe-index.txt"


def list_tracks() -> tuple[Track, ...]:
    return tuple(
        Track(
            name=prefix + "irs-reduction-threshold-" + side,
            submission_dir="ProximityPrize/Submission" + binary + side.title(),
            challenge="proximity-prize-" + prefix + "reduction-" + side,
            version=prefix + "irs-reduction-threshold-v" + version,
            theorem="ProximityPrize.Benchmark"
            + (".Binary" if binary else "")
            + (".Upper" if side == "upper" else "")
            + ".candidate",
            direction=MetricDirection.MAXIMIZE if side == "lower" else MetricDirection.MINIMIZE,
            domain_size=2 ** (21 if binary else 18),
            target="ProximityPrize.Benchmark." + binary + "Target" + side.title(),
            metric=("binary_" if binary else "") + "reduction_" + side + "_centibits",
            snapshot_best_bits=best,
            snapshot_best_version=prefix + "irs-reduction-threshold-v" + best_version,
        )
        for prefix, binary, side, version, best, best_version in (
            ("", "", "lower", "32", 71.0, "32"),
            ("", "", "upper", "26", 116.13, "1"),
            ("binary-", "Binary", "lower", "9", 64.63, "9"),
            ("binary-", "Binary", "upper", "9", 106.24, "3"),
        )
    )


def get_track(track_name: str = DEFAULT_TRACK) -> Track:
    for track in list_tracks():
        if track.name == track_name:
            return track
    raise ValueError("unknown Proximity Prize track")


def build_yukon_proximity_prize_problem(track_name: str = DEFAULT_TRACK) -> ProblemSpec:
    track = get_track(track_name)
    root = track.submission_dir
    return ProblemSpec(
        problem_id=PACK_ID if track_name == DEFAULT_TRACK else f"{PACK_ID}-{track_name}",
        title=f"Proximity Prize ({track_name})",
        description="Spot-check bits via offline guest Comparator; not a ranked service result. A timeout is not evidence against the proof.",
        repo_url=REPO,
        base_sha=PINNED_BASE_SHA,
        allowed_paths=(f"{root}/*.lean", f"{root}/score.txt", f"{root}/{track.claim_file}"),
        frozen_paths=(
            "scripts/**",
            "benchmark/**",
            "ProximityPrize/Benchmark/**",
            ".github/**",
            ".yukon/**",
            "benchmark.*",
            "setup.sh",
            "lakefile.*",
            "lake-manifest.json",
            "lean-toolchain",
            "challenges.json",
            "*/lakefile.lean",
            *(t.submission_dir + "/**" for t in list_tracks() if t != track),
        ),
        verifier=VerifierSpec(
            command=("python3", "-I", "-B", "/srv/swarmlab-verifier/verify_wrapper.py", track.name),
            timeout_seconds=29400,
            metric_key="score",
            direction=track.direction,
        ),
        baseline_metric=53.0 if track.lower else 128.0,
        tags=(
            PACK_ID,
            track_name,
            "lean4",
            "offline-only",
            "seed-claim-only",
            f"wrapper-sha256:{PINNED_WRAPPER_SHA256[:16]}",
        ),
    )


def _directory(path: Path) -> None:
    if (
        path.is_symlink()
        or any(parent.is_symlink() for parent in path.parents)
        or not path.is_dir()
    ):
        raise ValueError("missing or linked directory")


def _regular(path: Path, limit: int) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
        raise ValueError("linked, special or oversized file")
    return info


def _read(path: Path, limit: int) -> bytes:
    _directory(path.parent)
    pre_st = _regular(path, limit)
    with open(
        path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    ) as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or not os.path.samestat(pre_st, info)
        ):
            raise ValueError("changed or linked file")
        data = stream.read(limit + 1)
    if len(data) > limit or data.count(b"\n") > 65536:
        raise ValueError("oversized file")
    return data


def _artifact(name: str, track: Track) -> None:
    if name in ("score.txt", track.claim_file):
        return
    if (
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,199}\.lean", name)
        or name.lower() == "lakefile.lean"
    ):
        raise ValueError("not a flat submission artifact")


def _root(repo_root: Path, track: Track) -> Path:
    _directory(repo_root)
    _directory(repo_root / "ProximityPrize")
    root = repo_root / track.submission_dir
    _directory(root)
    return root


# Early rejection only. Accept the small quotation grammar used by local
# notation, not arbitrary strings or interpolation. Never strip live RHS code.
_BANNED = re.compile(
    r"#(?:eval|exit|check|reduce)|(?<![a-zA-Z0-9_])(?:sorry|sorryAx|admit|axiom|axioms|unsafe|native_decide|run_cmd|run_elab|run_meta|run_tac|initialize|builtin_initialize|implemented_by|extern|elab|elab_rules|macro|macro_rules|syntax|syntax_cat|(?<!\.)module|importModules|withImportModules|addDecl|modifyEnv|setEnv|skipKernelTC|ofReduceBool|ofReduceNat|trustCompiler|lcProof|byAsSorry)(?![a-zA-Z0-9_])"
)


def _scan(line: str, track: Track, depth: int = 0) -> int:
    parts: list[str] = []
    start = 0
    for marker in re.finditer(r"/-|-/|(?=--)", line):
        if not depth:
            parts.append(line[start : marker.start()])
            if not marker[0]:
                break
            if marker[0] == "-/":
                raise ValueError("unmatched block comment")
        if marker[0] == "/-":
            depth += 1
        elif marker[0] == "-/":
            depth -= 1
            start = marker.end()
    else:
        if not depth:
            parts.append(line[start:])
    line = " ".join(parts).strip()
    if '"' in line:
        head, arrow, rhs = line.partition("=>")
        if (
            not arrow
            or '"' in rhs
            or not head.startswith("local notation ")
            or not re.fullmatch(r"[\w\s():=,∂]*", re.sub(r'"[\w(),∂]+"', "", head))
        ):
            raise ValueError("unsupported Lean quotation")
    if re.fullmatch(r"#print\s+axioms\s+[\w.]+", line):
        return depth
    if _BANNED.search(line):
        raise ValueError("unsupported Lean text")
    if re.search(r"(?<![A-Za-z0-9_])import(?![A-Za-z0-9_])", line):
        match = re.fullmatch(r"[ \t]*import[ \t]+([A-Za-z_][A-Za-z0-9_.]*)[ \t]*", line)
        if not match:
            raise ValueError("ambiguous import")
        module = match[1]
        prefix = track.submission_dir.replace("/", ".") + "."
        if module == track.target or module.partition(".")[0] in (
            "Mathlib",
            "ArkLib",
            "CompPoly",
            "Init",
            "Std",
            "Batteries",
        ):
            return depth
        if not module.startswith(prefix) or not re.fullmatch(
            "[A-Za-z_][A-Za-z0-9_]*", module[len(prefix) :]
        ):
            raise ValueError("foreign import")
    return depth


def validate_candidate_patch(
    patch_diff: str, *, repo_root: Path, track_name: str = DEFAULT_TRACK
) -> PatchGuardResult:
    """Preflight on a private, quiescent checkout, never a shared mutable tree."""
    spec = build_yukon_proximity_prize_problem(track_name)
    track = get_track(track_name)
    if len(patch_diff) > MAX_BYTES or patch_diff.count("\n") > 65536:
        return PatchGuardResult(False, (), "oversized patch")
    guard = inspect_unified_diff(patch_diff, spec.allowed_paths, spec.frozen_paths, MAX_BYTES)
    if not guard.ok:
        return guard
    try:
        root = _root(repo_root, track)
        if not 1 <= len(guard.touched_paths) <= 128:
            raise ValueError("invalid file count")
        for path in guard.touched_paths:
            if not path.startswith(track.submission_dir + "/"):
                raise ValueError("wrong root")
            name = path[len(track.submission_dir) + 1 :]
            _artifact(name, track)
            if (root / name).is_symlink() or (root / name).exists():
                _regular(root / name, MAX_BYTES)
        headers = {f"+++ b/{path}" for path in guard.touched_paths}
        depth = 0
        for line in patch_diff.split("\n"):
            if line.startswith(("+++ /dev/null", "deleted file mode ")) or (
                line.startswith(("new file mode ", "index ")) and line.endswith(" 100755")
            ):
                raise ValueError("deletion or executable mode")
            if line.startswith("+") and line not in headers:
                depth = _scan(line[1:], track, depth)
            elif depth:
                raise ValueError("block comment crosses addition boundary")
        if depth:
            raise ValueError("unterminated block comment")
    except (ValueError, OSError) as exc:
        return PatchGuardResult(False, guard.touched_paths, str(exc))
    return guard


def _claim(track: Track, score: str, claim: str) -> dict[str, int]:
    if not re.fullmatch("0|[1-9][0-9]{0,4}", score) or int(score) > MAX_CENTIBITS:
        raise ValueError("invalid centibits")
    if track.lower:
        match = re.fullmatch("([1-9][0-9]{0,18})/([1-9][0-9]{0,18})", claim)
        if match and int(match[1]) < int(match[2]) < 2**63:
            return {"radius_numerator": int(match[1]), "radius_denominator": int(match[2])}
    elif re.fullmatch("[1-9][0-9]{0,6}", claim) and int(claim) <= track.domain_size // 2:
        return {"unsafe_index": int(claim)}
    raise ValueError("invalid claim")


def validate_submission_tree(
    repo_root: Path, *, track_name: str = DEFAULT_TRACK
) -> tuple[str, str]:
    """Check post-apply layout and return untrusted scalar strings, never a score."""
    track = get_track(track_name)
    root = _root(repo_root, track)
    remaining = 64 * MAX_BYTES
    with os.scandir(root) as entries:
        for count, entry in enumerate(entries, 1):
            path = Path(entry.path)
            if count > 4096:
                raise ValueError("too many artifacts")
            _artifact(path.name, track)
            remaining -= _regular(path, min(remaining, MAX_BYTES)).st_size
    _regular(root / "Solution.lean", MAX_BYTES)
    score = _read(root / "score.txt", 128).decode("ascii").removesuffix("\n")
    claim = _read(root / track.claim_file, 128).decode("ascii").removesuffix("\n")
    _claim(track, score, claim)
    return score, claim


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    if len(pairs) > 32 or any(len(key) > 128 for key, _ in pairs):
        raise ValueError("JSON key limit exceeded")
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _check_shape(value: object, depth: int = 0) -> None:
    # Archived results contain only objects and scalar fields.
    if depth > 8 or isinstance(value, list):
        raise ValueError("excessive nesting or unexpected array")
    if isinstance(value, dict):
        for child in cast(dict[str, object], value).values():
            _check_shape(child, depth + 1)


def _object(value: object, *keys: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(cast(dict[str, object], value)) != set(keys):
        raise ValueError("unexpected verifier schema")
    return cast(dict[str, object], value)


def _reject_number(_: str) -> object:
    raise ValueError("only integer JSON numbers supported")


def _audit(report: bytes, track: Track) -> None:
    text = report.decode("ascii").removesuffix("\n")
    if text == f"'{track.theorem}' does not depend on any axioms":
        return
    prefix = f"'{track.theorem}' depends on axioms: ["
    if not text.startswith(prefix) or not text.endswith("]"):
        raise ValueError("missing or malformed candidate axiom report")
    names = text[len(prefix) : -1].split(", ")
    if len(names) != len(set(names)) or not set(names) <= set(PERMITTED_AXIOMS):
        raise ValueError("invalid candidate axioms")


def parse_and_validate_score_json(
    raw: bytes,
    *,
    axiom_report: bytes,
    trusted_bundle_sha256: str,
    expected_commit: str,
    repo_root: Path,
    track_name: str = DEFAULT_TRACK,
) -> float:
    """Read a strict subset of scripts/write-verifier-score.py's *input*.

    The trusted digest must come from an independent authenticated archive for
    this checkout. It binds the result and a separate kernel audit, not stdout
    or files supplied by the candidate. Digest equality is not authentication.
    """
    track = get_track(track_name)
    if len(raw) > 65536 or raw.count(b"\n") > 4096 or len(axiom_report) > 512:
        raise ValueError("oversized evidence")
    if hashlib.sha256(raw + b"\0" + axiom_report).hexdigest() != trusted_bundle_sha256:
        raise ValueError("evidence digest mismatch")
    if not re.fullmatch("[0-9a-f]{40}", expected_commit):
        raise ValueError("expected full commit")
    _audit(axiom_report, track)
    try:
        decoded: object = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_float=_reject_number,
            parse_constant=_reject_number,
        )
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc
    _check_shape(decoded)
    status = _object(decoded, "id", "status", "resolved_commit", "challenge", "result")
    if (
        status["status"] != "verified"
        or status["resolved_commit"] != expected_commit
        or not isinstance(status["id"], str)
        or not status["id"].strip()
    ):
        raise ValueError("not verified for expected commit")
    if status["challenge"] != {"challenge": track.challenge, "version": track.version}:
        raise ValueError("wrong challenge or version")
    result = _object(status["result"], "score", "metrics")
    score = _object(result["score"], "value", "unit", "scale", "metric", "direction")
    value = score["value"]
    if not isinstance(value, str) or score != {
        "value": value,
        "unit": "bits",
        "scale": 100,
        "metric": track.metric,
        "direction": track.direction.value,
    }:
        raise ValueError("wrong score policy")
    claimed, claim = validate_submission_tree(repo_root, track_name=track_name)
    expected = _claim(track, value, claim)
    proof = result["metrics"]
    # Some independent results carry the API's source-evidence marker.
    if not isinstance(proof, dict):
        raise ValueError("missing proof metrics")
    metrics = cast(dict[str, object], proof)
    if metrics.get("evidence") == "sources":
        metrics = {k: v for k, v in metrics.items() if k != "evidence"}
    if value != claimed or any(type(v) is not int for v in metrics.values()) or metrics != expected:
        raise ValueError("claim mismatch")
    return int(value) / 100


def _render(data: object) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def render_yukon_proximity_prize_manifest() -> bytes:
    return _render(
        {
            "pack_id": PACK_ID,
            "version": 1,
            "default_track": DEFAULT_TRACK,
            "lean_toolchain": LEAN_TOOLCHAIN,
            "permitted_axioms": PERMITTED_AXIOMS,
            "local_max_centibits": MAX_CENTIBITS,
            "scale": 100,
            "proof_status": "Lean unavailable on build host; no proof checked. No external submission.",
            "api_snapshot": {
                "source": "https://api.yukon.org/api/challenges",
                "retrieved_at": "2026-12-24T19:47:24Z",
                "challenge": "proximity-prize/proximity-prize",
                "sourceRef": PINNED_BASE_SHA,
                "policy": "Dated leaderboard observations only; not proof or pass criteria.",
            },
            "sources": {
                "repository_retrieved_at": "2026-12-24T19:40Z",
                "routing": "benchmark.json, challenges.json, scripts/benchmark_profiles.py",
                "seeds": "README.md (53.00 lower, 128.00 upper; claims only)",
                "axioms": "README.md, benchmark/comparator-binary.json",
                "toolchain": "lean-toolchain",
                "score": "scripts/write-verifier-score.py, scripts/write-benchmark-score.py",
            },
            "unverified": [
                "128 universal ceiling (scripts/benchmark_contract.py allows 100000 centibits)",
            ],
            "tracks": [
                {
                    "name": t.name,
                    "challenge": t.challenge,
                    "version": t.version,
                    "theorem": t.theorem,
                    "metric": t.metric,
                    "api_snapshot": {
                        "status": "open",
                        "mode": "scalar",
                        "baselineScore": build_yukon_proximity_prize_problem(
                            t.name
                        ).baseline_metric,
                        "currentBestScore": t.snapshot_best_bits,
                        "currentBestChallengeVersion": t.snapshot_best_version,
                    },
                    "target": t.target,
                    "domain_size": t.domain_size,
                    "editable_path": t.submission_dir,
                    "score_path": f".yukon/{t.name}-score.json",
                    "problem": build_yukon_proximity_prize_problem(t.name).model_dump(mode="json"),
                }
                for t in list_tracks()
            ],
        }
    )


def render_yukon_proximity_prize_lock() -> bytes:
    return _render(
        {
            "pack_id": PACK_ID,
            "wrapper_sha256": PINNED_WRAPPER_SHA256,
            "manifest_sha256": hashlib.sha256(render_yukon_proximity_prize_manifest()).hexdigest(),
        }
    )


def verify_yukon_proximity_prize_pack(pack_dir: Path, lock_path: Path) -> None:
    """Byte equality also rejects duplicate keys, alternate types and non-finites."""
    _directory(pack_dir)
    if lock_path != pack_dir / "lock.json":
        raise ValueError("wrong lock path")
    try:
        if (
            hashlib.sha256(_read(pack_dir / "verify_wrapper.py", MAX_BYTES)).hexdigest()
            != PINNED_WRAPPER_SHA256
        ):
            raise ValueError("wrapper digest drift")
        with os.scandir(pack_dir) as entries:
            for entry in entries:
                path = Path(entry.path)
                if path.name not in (
                    "manifest.json",
                    "lock.json",
                    "README.md",
                    "verify_wrapper.py",
                ):
                    raise ValueError("unexpected pack file")
                _regular(path, MAX_BYTES)
        for path, expected in (
            (pack_dir / "manifest.json", render_yukon_proximity_prize_manifest()),
            (lock_path, render_yukon_proximity_prize_lock()),
        ):
            if _read(path, len(expected)) != expected:
                raise ValueError(f"{path.name} drift")
    except OSError as exc:
        raise ValueError("unreadable pack") from exc
