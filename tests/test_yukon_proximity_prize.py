"""Offline tests: synthetic service results, never Lean proof receipts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters import yukon_proximity_prize as pack

PACK = Path(__file__).parents[1] / "problems" / pack.PACK_ID
TRACK = pack.get_track()


def _tree(repo: Path, t: pack.Track = TRACK) -> Path:
    root = repo / t.submission_dir
    root.mkdir(parents=True)
    (root / "Solution.lean").write_text("import " + t.target + "\n")
    (root / "score.txt").write_text("5300\n" if t.lower else "12800\n")
    (root / t.claim_file).write_text("1/4\n" if t.lower else f"{t.domain_size // 2}\n")
    return root


def _report(t: pack.Track = TRACK) -> bytes:
    return f"'{t.theorem}' depends on axioms: [propext, Classical.choice, Quot.sound]\n".encode()


def _status(t: pack.Track = TRACK) -> bytes:
    return json.dumps(
        {
            "status": "verified",
            "id": "fixture",
            "resolved_commit": pack.PINNED_BASE_SHA,
            "challenge": {"challenge": t.challenge, "version": t.version},
            "result": {
                "score": {
                    "metric": t.metric,
                    "unit": "bits",
                    "scale": 100,
                    "value": "5300" if t.lower else "12800",
                    "direction": t.direction.value,
                },
                "metrics": {"radius_numerator": 1, "radius_denominator": 4}
                if t.lower
                else {"unsafe_index": t.domain_size // 2},
            },
        }
    ).encode()


def _parse(
    repo: Path,
    raw: bytes,
    report: bytes = _report(),
    t: pack.Track = TRACK,
    *,
    digest: str | None = None,
) -> float:
    return pack.parse_and_validate_score_json(
        raw,
        axiom_report=report,
        expected_commit=pack.PINNED_BASE_SHA,
        repo_root=repo,
        track_name=t.name,
        trusted_bundle_sha256=digest
        if digest is not None
        else hashlib.sha256(raw + b"\0" + report).hexdigest(),
    )


@pytest.mark.parametrize(
    ("name", "suffix", "direction", "seed"),
    [
        ("irs-reduction-threshold-lower", "Lower", "maximize", 53),
        ("irs-reduction-threshold-upper", "Upper", "minimize", 128),
        ("binary-irs-reduction-threshold-lower", "BinaryLower", "maximize", 53),
        ("binary-irs-reduction-threshold-upper", "BinaryUpper", "minimize", 128),
    ],
)
def test_routes(tmp_path: Path, name: str, suffix: str, direction: str, seed: int) -> None:
    t = pack.get_track(name)
    assert t.submission_dir == "ProximityPrize/Submission" + suffix
    problem = pack.build_yukon_proximity_prize_problem(name)
    assert problem.verifier.direction.value == direction
    assert problem.verifier.command == (
        "python3",
        "-I",
        "-B",
        "/srv/swarmlab-verifier/verify_wrapper.py",
        name,
    )
    assert problem.verifier.timeout_seconds == 29_400
    assert _wrapper().TIMEOUT == 28_800
    assert problem.baseline_metric == seed
    _tree(tmp_path, t)
    assert _parse(tmp_path, _status(t), _report(t), t) == seed
    constructive = f"'{t.theorem}' does not depend on any axioms\n".encode()
    assert _parse(tmp_path, _status(t), constructive, t) == seed
    with pytest.raises(ValueError, match="axiom"):
        _parse(tmp_path, _status(t), constructive + _report(t), t)
    assert pack.validate_candidate_patch(
        _patch(t.submission_dir + "/Solution.lean", "import " + t.target),
        repo_root=tmp_path,
        track_name=name,
    ).ok


def test_snapshot_claim_only(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "score.txt").write_text("6463\n")
    (root / "radius.txt").write_text("79269503/268435456\n")
    assert pack.validate_submission_tree(tmp_path) == ("6463", "79269503/268435456")
    with pytest.raises(ValueError, match="mismatch"):
        _parse(tmp_path, _status())


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b'"5300"', v)
        for v in [
            b"5300",
            b'"05300"',
            b'"53.00"',
            b'"5301"',
            b"true",
            b"NaN",
            b"Infinity",
            b"-Infinity",
            b"1e999",
            b'"5300", "value": "5300"',
        ]
    ]
    + [
        (b'"scale": 100', b'"scale": 1'),
        (b'"verified"', b'"pending"'),
        (b"maximize", b"minimize"),
        (b'bits"', b'bytes"'),
        (b"binary_reduction_lower_centibits", b"binary_reduction_upper_centibits"),
        (b"v9", b"v8"),
        (b"binary-reduction", b"reduction"),
        (b'"radius_numerator": 1', b'"radius_numerator": true'),
        (b'"radius_denominator": 4', b'"radius_denominator": 5'),
        (pack.PINNED_BASE_SHA.encode(), b"a" * 40),
        (b'"id":', b'"score": 53, "id":'),
    ],
)
def test_hostile_result(tmp_path: Path, old: bytes, new: bytes) -> None:
    _tree(tmp_path)
    assert old in _status()
    with pytest.raises(ValueError):
        _parse(tmp_path, _status().replace(old, new))


def test_forged_or_above_local_cap(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        _parse(tmp_path, _status(), digest="0" * 64)
    with pytest.raises(ValueError):
        _parse(tmp_path, b'{"score":53,"metrics":{"verified":true}}')
    (root / "score.txt").write_text("12801")
    with pytest.raises(ValueError, match="centibits"):
        _parse(tmp_path, _status().replace(b"5300", b"12801"))


@pytest.mark.parametrize(
    "report",
    [
        b"",
        b"[]",
        b"propext",
        _report() * 2,
        _report() + b"noise",
        _report().replace(b"Binary.", b""),
        _report().replace(b"propext", b"sorryAx"),
        _report().replace(b"propext", b"propext, propext"),
        _report().replace(b"Quot.sound", b"Quot.soundX"),
    ],
)
def test_bad_audit(tmp_path: Path, report: bytes) -> None:
    _tree(tmp_path)
    with pytest.raises(ValueError, match="axiom"):
        _parse(tmp_path, _status(), report)


def _patch(path: str, line: str = "example : True := by trivial") -> str:
    return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+{line}\n"


@pytest.mark.parametrize(
    "name",
    [
        "lakefile.lean",
        "setup.sh",
        "x.lean/evil.lean",
        "unsafe-index.txt",
        "../Benchmark/TargetLower.lean",
        "a.olean",
        "Foo.lean/score.txt",
        "evil.py",
    ],
)
def test_artifact(tmp_path: Path, name: str) -> None:
    _tree(tmp_path)
    assert not pack.validate_candidate_patch(
        _patch(TRACK.submission_dir + "/" + name), repo_root=tmp_path
    ).ok


@pytest.mark.parametrize(
    "line",
    [
        "axiom cheat : False",
        "by sorry",
        "admit",
        "run_tac foo",
        "run_cmd foo",
        "run_meta foo",
        "run_elab foo",
        "macro foo",
        "macro_rules foo",
        "syntax foo",
        "syntax_cat foo",
        "module",
        "unsafe def x := 1",
        "elab foo",
        "elab_rules foo",
        "unsafe",
        "sorryAx",
        "axioms x : False",
        "initialize foo",
        "builtin_initialize foo",
        "implemented_by foo",
        "extern foo",
        "importModules foo",
        "withImportModules foo",
        "addDecl foo",
        "modifyEnv foo",
        "setEnv foo",
        "debug.skipKernelTC",
        "set_option debug.byAsSorry true",
        "Lean.ofReduceBool",
        "Lean.ofReduceNat",
        "Lean.trustCompiler",
        "Lean.lcProof",
        "import Foreign.Data",
        "#exit",
        "#check foo",
        "#reduce foo",
        "#print axioms X axiom bad : False",
        'local notation "Q" => sorry',
        'local notation "Q" => s!"{1}"',
        "/- outer /- inner -/ -/ admit",
        'def s := "--"; axiom bad : False',
        "/- unclosed",
        "native_decide",
        "import ProximityPrize.Benchmark.TargetLower",
        "import ProximityPrize.SubmissionUpper.X",
        's!"{foo}"',
        "#eval 1",
    ],
)
def test_static_filter(tmp_path: Path, line: str) -> None:
    _tree(tmp_path)
    assert not pack.validate_candidate_patch(
        _patch(TRACK.submission_dir + "/Solution.lean", line), repo_root=tmp_path
    ).ok


def test_frozen_and_links(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    path = TRACK.submission_dir + "/Solution.lean"
    for other in [
        ".yukon/x-score.json",
        "scripts/write-verifier-score.py",
        "benchmark.sh",
        "ProximityPrize/SubmissionLower/Solution.lean",
        "lakefile.toml",
        "lean-toolchain",
        "ProximityPrize/Benchmark/BinaryTargetLower.lean",
    ]:
        assert not pack.validate_candidate_patch(
            _patch(path) + _patch(other), repo_root=tmp_path
        ).ok
    for mode in ["120000", "100755"]:
        diff = f"diff --git a/{path} b/{path}\nnew file mode {mode}\n" + _patch(path)
        assert not pack.validate_candidate_patch(diff, repo_root=tmp_path).ok
    (root / "Solution.lean").unlink()
    (root / "Solution.lean").symlink_to("missing")
    assert not pack.validate_candidate_patch(_patch(path), repo_root=tmp_path).ok
    with pytest.raises(ValueError):
        pack.validate_submission_tree(tmp_path)
    root.rename(tmp_path / "outside")
    root.symlink_to(tmp_path / "outside", target_is_directory=True)
    assert not pack.validate_candidate_patch(_patch(path), repo_root=tmp_path).ok


def test_pack() -> None:
    pack.verify_yukon_proximity_prize_pack(PACK, PACK / "lock.json")
    assert len(pack.list_tracks()) == 4
    with pytest.raises(ValueError):
        pack.get_track("lower")


@pytest.mark.parametrize("name", ["lock.json", "manifest.json"])
@pytest.mark.parametrize("mutation", ["drift", "duplicate", "link", "missing"])
def test_drift(tmp_path: Path, name: str, mutation: str) -> None:
    root = shutil.copytree(PACK, tmp_path / "pack")
    path = root / name
    data = path.read_bytes()
    path.unlink()
    if mutation == "link":
        path.symlink_to(PACK / name)
    elif mutation == "duplicate":
        path.write_bytes(b'{"pack_id":"x",' + data[1:])
    elif mutation == "drift":
        path.write_bytes(data.replace(b"yukon", b"Yukon"))
    with pytest.raises(ValueError):
        pack.verify_yukon_proximity_prize_pack(root, root / "lock.json")


def test_fractional_bits_and_wrong_track(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "score.txt").write_text("5299\n")
    assert _parse(tmp_path, _status().replace(b"5300", b"5299")) == 52.99
    other = pack.get_track("irs-reduction-threshold-lower")
    with pytest.raises(ValueError, match="challenge"):
        _parse(tmp_path, _status(other).replace(b"5300", b"5299"))


def test_api_snapshot_shape_not_a_threshold(tmp_path: Path) -> None:
    # Synthetic envelope with the binary lower currentBestMetrics.proofMetrics shape.
    root = _tree(tmp_path)
    (root / "score.txt").write_text("6463\n")
    (root / "radius.txt").write_text("79269503/268435456\n")
    raw = (
        _status()
        .replace(b"5300", b"6463")
        .replace(
            b'"radius_numerator": 1, "radius_denominator": 4',
            b'"evidence": "sources", "radius_numerator": 79269503, "radius_denominator": 268435456',
        )
    )
    assert TRACK.metric == "binary_reduction_lower_centibits"
    assert _parse(tmp_path, raw) == 64.63
    with pytest.raises(ValueError):
        _parse(tmp_path, raw.replace(b'"sources"', b'"unknown"'))
    assert [(t.snapshot_best_bits, t.snapshot_best_version) for t in pack.list_tracks()] == [
        (71, "irs-reduction-threshold-v32"),
        (116.13, "irs-reduction-threshold-v1"),
        (64.63, "binary-irs-reduction-threshold-v9"),
        (106.24, "binary-irs-reduction-threshold-v3"),
    ]


# Stub-only guest tests. No upstream code, Lean, systemd services or proofs run.
WRAPPER = PACK / "verify_wrapper.py"


def _wrapper() -> Any:
    spec = importlib.util.spec_from_file_location("prize_wrapper", WRAPPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Keep bytecode out of the sealed pack directory.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "dont_write_bytecode", True)
        spec.loader.exec_module(module)
    return module


def test_guest_not_installed(tmp_path: Path) -> None:
    _tree(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(WRAPPER), TRACK.name],
        cwd=tmp_path,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 3 and proc.stdout == b""
    assert b"Proximity verification unavailable:" in proc.stderr
    assert b"prebuilt Lean" in proc.stderr or b"proximity-runtime.json" in proc.stderr


def _stub_score(t: pack.Track) -> str:
    kind = "floor" if t.lower else "ceiling"
    bits = 53.0 if t.lower else 128.0
    metrics: dict[str, object] = {
        "bits": bits,
        "field": "BF64.Ext3" if t.name.startswith("binary-") else "KoalaBear^6",
        "code": "interleaved-Reed-Solomon",
        "domainKind": "additive-polynomial-basis"
        if t.name.startswith("binary-")
        else "multiplicative-NTT",
        "totalDimension": 2**26 if t.name.startswith("binary-") else 2**20,
        "interleaving": 64 if t.name.startswith("binary-") else 8,
        "baseDimension": t.domain_size // 2,
        "arklibRev": "a" * 40,
        "compPolyRev": "b" * 40,
        "compPolyUrl": "https://example.org/CompPoly",
        "claimKind": "certified-extractor-error-safe-radius"
        if t.lower
        else "winning-set-unsafe-suffix",
        "reductionQuantity": "ToyProblem.Impl.IRS.certifiedGammaError"
        if t.lower
        else "ToyProblem.winningSetDensity",
        "spotCheckExpression": "(1 - radius)^128" if t.lower else "(1 - unsafeRadius)^128",
        "centibits": int(bits * 100),
        "track": t.name,
        "theorem": t.theorem,
        "leanToolchain": pack.LEAN_TOOLCHAIN,
        "submissionRev": pack.PINNED_BASE_SHA,
        "domainSize": t.domain_size,
        "repetitions": 128,
        "locallyKernelChecked": True,
        "independentVerified": False,
        "launchEligible": False,
        "verified": False,
        "verificationAuthority": "local-comparator-diagnostic",
        "metric": f"threshold_spot_{kind}_centibits",
        "direction": f"induced-spot-check-bit-{kind}",
        "axioms": list(pack.PERMITTED_AXIOMS),
    }
    if t.lower:
        metrics.update(
            radiusExact="1/4",
            radius=0.25,
            reductionErrorTarget="2^-128",
            winningSetRelation="certified extractor error upper-bounds winning-set soundness",
        )
    else:
        metrics.update(
            unsafeRadius=0.5,
            winningSetTarget="2^-128",
            unsafeIndex=t.domain_size // 2,
            unsafeRadiusExact=f"{t.domain_size // 2}/{t.domain_size}",
        )
    return json.dumps({"score": bits, "metrics": metrics})


def _stub_guest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, t: pack.Track, *, mode: str = "success"
) -> Any:
    w = _wrapper()
    w.STAGE = stage = tmp_path / "guest"
    w.RUNTIME = runtime = tmp_path / "runtime.json"
    w.LEAN_BIN = lean = tmp_path / "lean-bin"
    # The real wrapper creates its shim. Substitute only the absolute guest
    # binaries it calls so the test can observe actual argv and cleanup.
    runner = tmp_path / "stub-run"
    runner.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > unit-args\n')
    runner.chmod(0o700)
    w.SYSTEMD_RUN = str(runner)
    ctl = tmp_path / "stub-ctl"
    ctl.write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/ctl-args"\n')
    ctl.chmod(0o700)
    w.SYSTEMCTL = str(ctl)
    w.TIMEOUT = 0.2 if mode == "timeout" else 5
    candidate = tmp_path / "candidate"
    _tree(candidate, t)
    monkeypatch.chdir(candidate)
    monkeypatch.setattr(sys, "argv", [str(WRAPPER), t.name])
    monkeypatch.setenv("BENCHMARK_INSECURE_LOCAL", "untrusted")
    for folder in (".lake", ".yukon", "ProximityPrize/Benchmark", "scripts", "benchmark"):
        (stage / folder).mkdir(parents=True)
    hashes: dict[str, str] = {}
    for tool in [lean / "lean", lean / "lake", lean / "leanchecker", *(stage / x for x in w.TOOLS)]:
        tool.parent.mkdir(exist_ok=True, parents=True)
        tool.write_text("#!/bin/sh\nexit " + ("1" if mode == "proof" else "0") + "\n")
        tool.chmod(0o700)
        hashes[str(tool)] = hashlib.sha256(tool.read_bytes()).hexdigest()
    fallback = lean / "systemd-run"
    fallback.write_text("#!/bin/sh\nexit 99\n")
    fallback.chmod(0o700)
    runtime.write_text(json.dumps({"sourceRef": pack.PINNED_BASE_SHA, "sha256": hashes}))
    result = _stub_score(t)
    if mode in ("integer", "zero"):
        bits = 53 if mode == "integer" else 0
        (candidate / t.submission_dir / "score.txt").write_text(str(bits * 100))
        result = result.replace("53.0", str(bits)).replace("5300", str(bits * 100))
    out = stage / ".yukon" / f"{t.name}-score.json"
    out.write_text(result)
    selector = ("binary-" if t.name.startswith("binary-") else "") + (
        "lower" if t.lower else "upper"
    )
    script = f"""#!/bin/sh
set -eu
test "$1" = {selector}
test -z "${{BENCHMARK_INSECURE_LOCAL+x}}"
test -f {t.submission_dir}/Solution.lean
test ! -e {out.relative_to(stage)}
test "$PATH" = "$HOME:{lean}:/usr/bin:/bin"
echo "$$" > shell-pid
systemd-run --user --wait --pipe -- stub-command
./{w.TOOLS[0]}
echo '{{"score": 999}}'
"""
    if mode == "terminate":
        script += 'kill -TERM "$PPID"; sleep 12\n'
    if mode == "timeout":
        script += "sleep 12\n"
    if mode == "oversize":
        script += "head -c 5000000 /dev/zero\n"
    if mode != "stale":
        result = {
            "forged": result.replace('"score": 53.0', '"score": 54.0'),
            "track": result.replace(t.name, "wrong-track"),
            "duplicate": result.replace('"score":', '"score": 53.0, "score":'),
            "direction": result.replace("bit-floor", "bit-ceiling"),
            "revision": result.replace(pack.PINNED_BASE_SHA, "b" * 40),
            "version": result.replace('"metrics": {', '"metrics": {"challengeVersion": "v1",'),
            "nan": result.replace("53.0", "NaN"),
            "axiom": result.replace("Quot.sound", "sorryAx"),
            "claim": result.replace("1/4", "2/5"),
        }.get(mode, result)
        script += f"cat > {out.relative_to(stage)} <<'JSON'\n{result}\nJSON\n"
    benchmark = stage / "benchmark.sh"
    benchmark.write_text(script)
    benchmark.chmod(0o700)
    w.FROZEN = w.frozen_digest()
    if mode == "manager":
        ctl.write_text("#!/bin/sh\nexit 1\n")
    if mode == "tamper":
        benchmark.write_text(script + "exit 0\n")
    if mode == "missing-digest":
        runtime.write_text(json.dumps({"sourceRef": pack.PINNED_BASE_SHA, "sha256": {}}))
    if mode == "wrong-pin":
        runtime.write_text(json.dumps({"sourceRef": "a" * 40, "sha256": hashes}))
    if mode == "missing":
        (stage / w.TOOLS[1]).unlink()
    if mode == "wrong-tool":
        (stage / w.TOOLS[0]).write_text("#!/bin/sh\ntrue\n")
    if mode == "symlink":
        (candidate / t.submission_dir / "Foo.lean").symlink_to("Solution.lean")
    return w


@pytest.mark.parametrize("t", pack.list_tracks())
def test_stub_guest_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    t: pack.Track,
) -> None:
    w = _stub_guest(tmp_path, monkeypatch, t)
    assert w.main() == 0
    args = (tmp_path / "guest/unit-args").read_text().splitlines()
    assert "--property=ProtectSystem=strict" in args
    assert "--property=NoNewPrivileges=yes" in args
    assert f"--property=ReadWritePaths={w.STAGE}/.lake" in args
    assert f"--unit=proximity-{os.getpid()}.service" in args
    assert f"--property=RuntimeMaxSec={w.TIMEOUT}" in args
    assert args[-5:] == ["--user", "--wait", "--pipe", "--", "stub-command"]
    assert capsys.readouterr().out == ('{"score":53.0}\n' if t.lower else '{"score":128.0}\n')


@pytest.mark.parametrize(
    "mode",
    [
        "proof",
        "stale",
        "forged",
        "track",
        "timeout",
        "oversize",
        "missing",
        "manager",
        "missing-digest",
        "wrong-pin",
        "tamper",
        "wrong-tool",
        "duplicate",
        "direction",
        "nan",
        "revision",
        "version",
        "claim",
        "axiom",
        "symlink",
    ],
)
def test_stub_guest_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    w = _stub_guest(tmp_path, monkeypatch, TRACK, mode=mode)
    unavailable = mode in {
        "timeout",
        "oversize",
        "manager",
        "tamper",
        "missing",
        "missing-digest",
        "wrong-pin",
        "wrong-tool",
    }
    assert w.main() == (3 if unavailable else 1)
    captured = capsys.readouterr()
    assert (
        not captured.out
        and ("verification unavailable" if unavailable else "verification failed") in captured.err
    )
    if mode == "timeout":
        assert "timeout" in captured.err
    if mode == "oversize":
        assert "output limit" in captured.err


def test_wrapper_drift(tmp_path: Path) -> None:
    root = shutil.copytree(PACK, tmp_path / "pack")
    (root / "verify_wrapper.py").write_text("changed")
    with pytest.raises(ValueError, match="wrapper digest"):
        pack.verify_yukon_proximity_prize_pack(root, root / "lock.json")


def test_ordinary_lean_additions(tmp_path: Path) -> None:
    _tree(tmp_path)
    lines = [
        "import Std.Data.HashMap",
        "import Batteries.Data.Rat.Basic",
        "import Init.Data.Nat.Bitwise",
        "-- import is mentioned in a comment",
        "/-! The unsafe module contains /- admit -/ examples",
        "and native_decide in documentation. -/",
        'local notation "R" => Nat',
        'local notation (priority := high) "φ("x")" => id x',
        "let m := sample.module",
        "#print axioms Example.result",
    ]
    patch = (
        f"--- /dev/null\n+++ b/{TRACK.submission_dir}/Extra.lean\n@@ -0,0 +1,{len(lines)} @@\n"
        + "".join("+" + line + "\n" for line in lines)
    )
    assert pack.validate_candidate_patch(patch, repo_root=tmp_path).ok
    assert not pack.validate_candidate_patch(
        patch.replace("documentation. -/", "documentation. -/ axiom bad : False"),
        repo_root=tmp_path,
    ).ok


@pytest.mark.parametrize("mode", ["header", "metadata"])
def test_deletion_rejected(tmp_path: Path, mode: str) -> None:
    _tree(tmp_path)
    path = TRACK.submission_dir + "/Solution.lean"
    patch = (
        f"--- a/{path}\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
        if mode == "header"
        else f"diff --git a/{path} b/{path}\ndeleted file mode 100644\n" + _patch(path)
    )
    assert not pack.validate_candidate_patch(patch, repo_root=tmp_path).ok


@pytest.mark.parametrize("track", [t for t in pack.list_tracks() if not t.lower])
def test_upper_index_bound(tmp_path: Path, track: pack.Track) -> None:
    root = _tree(tmp_path, track)
    assert pack.validate_candidate_patch(
        _patch(f"{track.submission_dir}/{track.claim_file}", "123"),
        repo_root=tmp_path,
        track_name=track.name,
    ).ok
    (root / track.claim_file).write_text(str(track.domain_size // 2 + 1))
    with pytest.raises(ValueError, match="invalid index"):
        _wrapper().submission(root, False, track.domain_size)
    with pytest.raises(ValueError, match="invalid claim"):
        pack.validate_submission_tree(tmp_path, track_name=track.name)


@pytest.mark.parametrize("mode", ["timeout", "terminate"])
def test_stub_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    w = _stub_guest(tmp_path, monkeypatch, TRACK, mode=mode)
    kills: list[tuple[int, int]] = []
    killpg = os.killpg

    def observe(group: int, sig: int) -> None:
        kills.append((group, sig))
        killpg(group, sig)

    monkeypatch.setattr(os, "killpg", observe)
    previous = signal.getsignal(signal.SIGTERM)
    assert w.main() == 3
    assert signal.getsignal(signal.SIGTERM) is previous
    pid = int((tmp_path / "guest/shell-pid").read_text())
    assert kills == [(pid, signal.SIGKILL)]
    assert (tmp_path / "ctl-args").read_text().splitlines()[
        -1
    ] == f"--user stop proximity-{os.getpid()}.service"


@pytest.mark.parametrize("rel", ["benchmark-results", "scripts/__pycache__", TRACK.submission_dir])
def test_dirty_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel: str) -> None:
    w = _stub_guest(tmp_path, monkeypatch, TRACK)
    (w.STAGE / rel).mkdir()
    assert w.main() == 3
    assert not (w.STAGE / "shell-pid").exists()


@pytest.mark.parametrize("mode", ["integer", "zero"])
def test_integer_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    w = _stub_guest(tmp_path, monkeypatch, TRACK, mode=mode)
    assert w.verify(TRACK.name) == (53 if mode == "integer" else 0)
