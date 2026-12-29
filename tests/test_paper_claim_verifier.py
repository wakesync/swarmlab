"""Real paired executions and negative controls."""

import gc
import json
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import pairwise
from operator import eq
from pathlib import Path
from random import Random
from typing import cast

import pytest
from pydantic import ValidationError

from swarmlab.cluster import rootfs_manifest
from swarmlab.contracts.pack_spec import PackSpecError, parse_pack_spec
from swarmlab.science import benchmark_worker as worker
from swarmlab.science import paper_claim_verifier as verifier
from swarmlab.science.benchmark_papers import benchmark_papers
from swarmlab.science.paper_claim_verifier import (
    ClaimCheckSpec,
    GuestArtifact,
    GuestImage,
    GuestRootfs,
    PaperSpec,
    adversarial_checks,
    compile_claim_to_pack_spec,
    verify_paper,
)

PAPERS = benchmark_papers()
SAVINGS = ((370,) * 3, (16254,) * 3, (34668, 34751, 34952))


def with_claim(paper: PaperSpec, check: dict[str, object], **update: object) -> PaperSpec:
    claim = paper.claims[0]
    changed = claim.model_copy(update={"check": claim.check.model_copy(update=check), **update})
    return paper.model_copy(update={"claims": (changed,)})


def run_pack(paper: PaperSpec, cwd: Path) -> subprocess.CompletedProcess[bytes]:
    """Act as a consumer that holds only the serialized pack."""
    text = compile_claim_to_pack_spec(paper, paper.claims[0]).pack.model_dump_json()
    command = parse_pack_spec(text).verify.command
    return subprocess.run((sys.executable, *command[1:]), cwd=cwd, env={}, capture_output=True)


def replace_first_command(monkeypatch: pytest.MonkeyPatch, script: str, timeout: int = 10) -> None:
    plan = compile_claim_to_pack_spec(PAPERS[0], PAPERS[0].claims[0])
    first = plan.runs[0].model_copy(
        update={"command": ("python3", "-I", "-c", script), "timeout_seconds": timeout}
    )
    bad = plan.model_copy(update={"runs": (first, *plan.runs[1:])})

    def compile_bad(*args: object) -> verifier.ExecutionPlan:
        return bad

    monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", compile_bad)


@pytest.mark.parametrize(("paper", "expected"), zip(PAPERS, SAVINGS, strict=True))
def test_executable(paper: PaperSpec, expected: tuple[int, ...]) -> None:
    claim = paper.claims[0]
    (receipt,) = verify_paper(paper)
    assert receipt.verdict == "VERIFIED" and receipt.savings == expected
    assert [run.exit_code for run in receipt.runs] == [0] * 6
    raw = worker.artifact(claim.check.metric, "optimized", 0)
    assert receipt.runs[1].stdout_sha256 == sha256(raw).hexdigest()
    assert receipt.receipt_id == verify_paper(paper)[0].receipt_id
    inflated, swapped = adversarial_checks(paper, claim)
    assert inflated.verdict == swapped.verdict == "CONTRADICTED"
    assert inflated.savings == expected and swapped.savings == tuple(-x for x in expected)
    assert inflated.receipt_id != receipt.receipt_id


@pytest.mark.parametrize("paper", PAPERS)
def test_pack_alone_decides_the_claim(paper: PaperSpec, tmp_path: Path) -> None:
    pack = compile_claim_to_pack_spec(paper, paper.claims[0]).pack
    run = run_pack(paper, tmp_path)
    payload = json.loads(run.stdout)
    (receipt,) = verify_paper(paper)
    assert (run.returncode, run.stderr, payload["verdict"]) == (0, b"", "VERIFIED")
    assert pack.verify.validate_output_payload(payload) == min(receipt.savings)
    assert (tuple(payload["costs"]), tuple(payload["savings"])) == (receipt.costs, receipt.savings)
    assert (payload["doi"], payload["reps"]) == (paper.doi, 3)
    assert pack.tags == (f"doi:{paper.doi}",)
    assert receipt.pack_sha256 == pack.spec_sha256()


@pytest.mark.parametrize(
    ("check", "update", "verdict"),
    [
        ({"minimum_saving": 34751}, {}, "INCONCLUSIVE"),
        ({"minimum_saving": 34751, "tolerance": 83}, {}, "VERIFIED"),
        ({"minimum_saving": 34751, "tolerance": 83}, {"reps": 6}, "INCONCLUSIVE"),
        ({"minimum_saving": 10**9}, {}, "CONTRADICTED"),
        ({}, {"baseline": "optimized", "proposed": "reference"}, "CONTRADICTED"),
    ],
)
def test_every_claim_field_reaches_both_verifiers(
    check: dict[str, object], update: dict[str, object], verdict: str, tmp_path: Path
) -> None:
    paper = with_claim(PAPERS[2], check, **update)
    (receipt,) = verify_paper(paper)
    run = run_pack(paper, tmp_path)
    payload = json.loads(run.stdout)
    assert receipt.verdict == payload["verdict"] == verdict
    assert receipt.savings == tuple(payload["savings"])
    assert run.returncode == (verdict != "VERIFIED")


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("weaken", ["minimum", "tolerance", "direction"])
def test_weakened_registered_claim_is_rejected(paper: PaperSpec, weaken: str) -> None:
    registered = paper.registration().minimum_saving
    checks: dict[str, dict[str, object]] = {
        "minimum": {"minimum_saving": 1},
        "tolerance": {"minimum_saving": registered, "tolerance": 1},
        "direction": {"direction": "higher"},
    }
    weak = with_claim(paper, checks[weaken])
    match = "direction is not registered" if weaken == "direction" else "weaker than the registered"
    with pytest.raises(ValidationError, match=match):
        verify_paper(weak)
    with pytest.raises(ValidationError, match=match):
        compile_claim_to_pack_spec(weak, weak.claims[0])


def test_judge_applies_the_direction() -> None:
    runs = [(10, [1]), (4, [1])]
    assert worker.judge(runs, "lower", 6, 0) == ([6], "VERIFIED", None)
    assert worker.judge(runs, "higher", 6, 0) == ([-6], "CONTRADICTED", None)


def test_wrong_algorithm_breaks_the_result_invariant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = Path(worker.__file__).read_text()
    broken = source.replace("_add(q, s)", "_add(q, r)")
    assert broken != source
    path = tmp_path / "broken_worker.py"
    path.write_text(broken)
    spec = spec_from_file_location("broken_worker", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec.loader.exec_module(module)
    monkeypatch.setattr(verifier, "workers", module)

    (receipt,) = verify_paper(PAPERS[0])
    assert (receipt.verdict, receipt.error) == ("CONTRADICTED", "result invariant failed")
    assert receipt.savings == () and len(receipt.costs) == 6
    run = run_pack(PAPERS[0], tmp_path)
    payload = json.loads(run.stdout)
    assert run.returncode == 1 and payload["error"] == receipt.error
    pack = compile_claim_to_pack_spec(PAPERS[0], PAPERS[0].claims[0]).pack
    with pytest.raises(PackSpecError):
        pack.verify.validate_output_payload(payload)


@pytest.mark.parametrize(
    ("field", "fault", "error"),
    [
        ('"cost":1168', '"cost":NaN', "ValueError"),
        ('"cost":1168', '"cost":Infinity', "ValueError"),
        ('"cost":1168', '"cost":1168,"cost":1168', "ValueError"),
        ('"cost":1168', '"cost":true', "PackSpecError"),
        ('"cost":1168', '"price":1168', "PackSpecError"),
        ('"cost":1168', '"cost":-1', "ValidationError"),
        ('"cost":1168', '"cost":0', "ValidationError"),
        ('"cost":1168', '"cost":1168.0', "ValidationError"),
        ('"cost":1168', '"cost":1000000001', "ValidationError"),
        ('"cost":1168', '"cost":1168,"extra":1', "ValidationError"),
        ('"case":"products"', '"case":"cells"', "PackSpecError"),
        ('"case":"products"', '"case":"other"', "ValidationError"),
        ('"arm":"reference"', '"arm":"optimized"', "PackSpecError"),
        ('"seed":0', '"seed":1', "PackSpecError"),
        ('"seed":0', '"seed":-1', "ValidationError"),
        ('"case"', '\udcff"case"', "UnicodeDecodeError"),
    ],
)
def test_bad_artifact(monkeypatch: pytest.MonkeyPatch, field: str, fault: str, error: str) -> None:
    good = worker.artifact("products", "reference", 0)
    raw = good.replace(field.encode(), fault.encode(errors="surrogateescape"))
    assert raw != good
    replace_first_command(monkeypatch, f"import sys;sys.stdout.buffer.write({raw!r})")
    (receipt,) = verify_paper(PAPERS[0])
    assert (receipt.verdict, receipt.error) == ("EXECUTION_ERROR", error)
    assert receipt.runs[0].stdout_sha256 == sha256(raw).hexdigest()


def test_output_must_be_an_object(monkeypatch: pytest.MonkeyPatch) -> None:
    replace_first_command(monkeypatch, "print([])")
    assert verify_paper(PAPERS[0])[0].error == "PackSpecError"


def test_wrong_result_from_a_process_is_a_contradiction(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.loads(worker.artifact("products", "reference", 0))
    payload["result"][0] += 1
    replace_first_command(monkeypatch, f"print({json.dumps(payload)!r})")
    (receipt,) = verify_paper(PAPERS[0])
    assert (receipt.verdict, receipt.error) == ("CONTRADICTED", "result invariant failed")


@pytest.mark.parametrize(
    ("suffix", "timeout", "error"),
    [
        ("import time;time.sleep(30)", 1, "TimeoutExpired"),
        ("sys.stderr.write('warning')", 10, "worker stderr"),
        ("sys.stdout.write(' ' * 8192)", 10, "worker stdout too large"),
        ("raise SystemExit(2)", 10, "worker exit code"),
    ],
)
def test_worker_failure_after_a_valid_artifact(
    monkeypatch: pytest.MonkeyPatch, suffix: str, timeout: int, error: str
) -> None:
    raw = worker.artifact("products", "reference", 0)
    script = f"import sys;sys.stdout.buffer.write({raw!r});sys.stdout.flush();{suffix}"
    replace_first_command(monkeypatch, script, timeout)
    (receipt,) = verify_paper(PAPERS[0])
    assert (receipt.verdict, receipt.error) == ("EXECUTION_ERROR", error)
    assert receipt.costs == () and receipt.runs[0].stdout_sha256 != sha256(b"").hexdigest()
    assert (receipt.runs[0].exit_code is None) == (error == "TimeoutExpired")


def test_receipt_separates_failures_with_equal_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    receipts: list[verifier.ClaimVerificationReceipt] = []
    for script in (
        "raise SystemExit(1)",
        "raise SystemExit(2)",
        "import sys;sys.stderr.write('a')",
        "import sys;sys.stderr.write('b')",
    ):
        with monkeypatch.context() as patch:
            replace_first_command(patch, script)
            receipts += verify_paper(PAPERS[0])
    assert len({receipt.runs[0].stdout_sha256 for receipt in receipts}) == 1
    assert len({receipt.runs for receipt in receipts}) == 4
    # The records alone separate the identifiers, whatever else the receipts hold.
    same = [receipts[0].model_copy(update={"runs": receipt.runs}) for receipt in receipts]
    assert len({receipt.receipt_id for receipt in same}) == 4


def test_silent_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    replace_first_command(monkeypatch, "pass")
    assert verify_paper(PAPERS[0])[0].verdict == "EXECUTION_ERROR"


@pytest.mark.parametrize("kept", [0, 4])
def test_missing_pair(monkeypatch: pytest.MonkeyPatch, kept: int) -> None:
    paper = PAPERS[0]
    plan = compile_claim_to_pack_spec(paper, paper.claims[0])

    def truncated(*args: object) -> verifier.ExecutionPlan:
        return plan.model_copy(update={"runs": plan.runs[:kept]})

    monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", truncated)
    assert verify_paper(paper)[0].error == "incomplete experiment plan"


def test_unexpected_interpreter_is_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    paper = PAPERS[0]
    plan = compile_claim_to_pack_spec(paper, paper.claims[0])
    last = plan.runs[-1]
    other = last.model_copy(update={"command": ("sh", *last.command[1:])})

    def compile_other(*args: object) -> verifier.ExecutionPlan:
        return plan.model_copy(update={"runs": (*plan.runs[:-1], other)})

    monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", compile_other)
    (receipt,) = verify_paper(paper)
    assert (receipt.verdict, receipt.error) == ("EXECUTION_ERROR", "unexpected interpreter")
    assert receipt.runs == ()


def test_repository_pin() -> None:
    for paper in PAPERS:
        pin = compile_claim_to_pack_spec(paper, paper.claims[0]).pack.repo_pin
        assert pin.repo_url == "https://github.com/wakesync/swarmlab.git"
        assert pin.base_sha == "0f5c760ddaa67cc1a228107537c882ad8ef4752c"


@pytest.mark.parametrize(
    "update",
    [
        {"doi": "10.9999/not-a-real-paper"},
        {"doi": PAPERS[1].doi},
        {"doi": PAPERS[0].doi + "\x00"},
        {"doi": PAPERS[0].doi + "\x7f"},
        {"title": "An unrelated paper"},
        {"title": PAPERS[1].title},
        {"title": PAPERS[1].title, "doi": PAPERS[1].doi},
        {"benchmark_id": "hirschberg-1975"},
        {"benchmark_id": "unknown"},
        {"claims": PAPERS[1].claims},
        {"claims": PAPERS[0].claims * 2},
        {"claims": ()},
        {"repo_pin": verifier.REPO_PIN.model_copy(update={"base_sha": "0" * 40})},
    ],
)
def test_unregistered_identity_is_rejected(update: dict[str, object]) -> None:
    paper = PAPERS[0].model_copy(update=update)
    with pytest.raises(ValidationError):
        PaperSpec.model_validate(paper)
    # model_copy skips validation, so the entry point has to repeat it.
    with pytest.raises(ValidationError):
        verifier.verify_paper_claim(paper, PAPERS[0].claims[0])


@pytest.mark.parametrize(
    "update",
    [
        {"minimum_saving": True},
        {"minimum_saving": 0},
        {"tolerance": 64},
        {"direction": "any"},
        {"extra": 1},
    ],
)
def test_invalid_check(update: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ClaimCheckSpec.model_validate({"metric": "products", "minimum_saving": 64, **update})


def test_receipt_provenance() -> None:
    (receipt,) = verify_paper(PAPERS[0])
    version = ".".join(map(str, sys.version_info[:3]))
    assert receipt.kind == "swarmlab.paper_claim_receipt.v1"
    assert version in receipt.python_version
    assert receipt.run_timeout_seconds == 10
    assert receipt.threshold_basis == "bounded_fixture"
    assert "order 2, 4 and 8" in receipt.fixture_scope
    assert receipt.guest_manifest_sha256 is None
    # The identifier is domain separated, not a bare hash of the record.
    assert receipt.receipt_id != verifier.canonical_sha256(receipt.model_dump(mode="json"))
    for field, value in (
        ("python_version", "CPython 0"),
        ("run_timeout_seconds", 11),
        ("backend", "firecracker_spec"),
        ("pack_sha256", "0" * 64),
    ):
        assert receipt.model_copy(update={field: value}).receipt_id != receipt.receipt_id


def test_sibling_claims_do_not_change_a_receipt() -> None:
    paper = PAPERS[0]
    claim = paper.claims[0]
    sibling = claim.model_copy(update={"claim_id": "sibling", "reps": 2})
    (alone,) = verify_paper(paper)
    first, second = verify_paper(paper.model_copy(update={"claims": (claim, sibling)}))
    assert first == alone and first.receipt_id == alone.receipt_id
    assert second.input_sha256 != first.input_sha256


def test_controls_need_a_registered_claim() -> None:
    with pytest.raises(ValueError, match="claim not registered"):
        adversarial_checks(PAPERS[0], PAPERS[1].claims[0])


@pytest.mark.parametrize(
    "argv",
    [
        ("run", "products", "optimised", "0"),
        ("run", "unknown", "optimized", "0"),
        ("run", "products", "optimized"),
        (),
    ],
)
def test_worker_cli_rejects_bad_arguments(argv: tuple[str, ...]) -> None:
    run = subprocess.run((sys.executable, "-I", worker.__file__, *argv), capture_output=True)
    assert run.returncode != 0 and run.stdout == b"" and run.stderr


def test_worker_verify_rejects_hand_written_claims() -> None:
    claim: dict[str, object] = {
        "backend": "local_isolated",
        "case": "products",
        "baseline": "reference",
        "proposed": "optimized",
        "reps": 2,
        "minimum_saving": 370,
        "tolerance": 0,
        "direction": "lower",
        "invariant": "equal_results",
    }

    def run(payload: dict[str, object]) -> subprocess.CompletedProcess[bytes]:
        argv = (sys.executable, "-I", worker.__file__, "verify", json.dumps(payload))
        return subprocess.run(argv, capture_output=True)

    assert run(claim).returncode == 0
    faults: tuple[dict[str, object], ...] = (
        {"reps": 1},
        {"reps": 0},
        {"reps": True},
        {"proposed": "reference"},
        {"minimum_saving": 0},
        {"minimum_saving": -1},
        {"minimum_saving": 0.5},
        {"tolerance": -1},
        {"tolerance": 370},
        {"tolerance": float("nan")},
        {"backend": "other"},
        {"invariant": "none"},
        {"direction": "any"},
    )
    missing = {key: value for key, value in claim.items() if key != "backend"}
    for payload in (*({**claim, **fault} for fault in faults), missing):
        bad = run(payload)
        assert bad.returncode != 0 and bad.stdout == b"" and bad.stderr, payload


def guest_paper(directory: Path) -> PaperSpec:
    """Write synthetic image files, not a bootable guest, and describe them."""

    def write(name: str, data: bytes, mode: int = 0o644) -> dict[str, object]:
        path = directory / name
        path.write_bytes(data)
        path.chmod(mode)
        return {"file": name, "sha256": sha256(data).hexdigest(), "size_bytes": len(data)}

    guest = GuestImage(
        firecracker_version="1.10.1",
        kernel=GuestArtifact.model_validate(write("vmlinux", b"kernel")),
        rootfs=GuestRootfs.model_validate(
            {**write("rootfs.ext4", b"\0" * 1080 + b"\x53\xef" + b"image"), "format": "ext4"}
        ),
        firecracker=GuestArtifact.model_validate(write("firecracker", b"vmm", 0o755)),
        jailer=GuestArtifact.model_validate(write("jailer", b"jailer", 0o755)),
    )
    return with_claim(PAPERS[1], {}, backend="firecracker_spec").model_copy(update={"guest": guest})


def test_guest_manifest_passes_the_repository_checker(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    paper = guest_paper(images)
    plan = compile_claim_to_pack_spec(paper, paper.claims[0])
    assert verifier.ExecutionPlan.model_validate_json(plan.model_dump_json()) == plan
    assert plan.guest is not None

    text = json.dumps(plan.guest.manifest)
    artifacts = json.loads(text)["artifacts"]
    pins = {
        "schema": rootfs_manifest.PINS_SCHEMA,
        "firecracker_version": "1.10.1",
        "sha256": {
            "manifest": sha256(text.encode()).hexdigest(),
            **{role: entry["sha256"] for role, entry in artifacts.items()},
        },
    }
    for path, content in (
        (images / artifacts["config"]["file"], plan.guest.config_json),
        (tmp_path / "manifest.json", text),
        (tmp_path / "pins.json", json.dumps(pins)),
    ):
        path.write_text(content)
        path.chmod(0o644)
    report = rootfs_manifest.verify(tmp_path / "manifest.json", tmp_path / "pins.json", images)
    assert report.failing == [] and report.verdict == "SECURITY_ACCEPTED"
    isolation = plan.pack.isolation
    assert report.facts["vcpu_count"] == isolation.vcpus
    assert report.facts["mem_size_mib"] == isolation.mem_mib


def test_guest_plan_is_never_verified_without_a_vm(tmp_path: Path) -> None:
    paper = guest_paper(tmp_path)
    (receipt,) = verify_paper(paper)
    assert (receipt.verdict, receipt.error) == ("INCONCLUSIVE", "guest not executed")
    assert receipt.runs == () and receipt.guest_manifest_sha256 is not None
    # The standalone pack must fail closed too, although its command could run without a VM.
    pack = compile_claim_to_pack_spec(paper, paper.claims[0]).pack
    run = run_pack(paper, tmp_path)
    payload = json.loads(run.stdout)
    assert (run.returncode, run.stderr) == (1, b"")
    assert (payload["verdict"], payload["error"]) == ("INCONCLUSIVE", "guest not executed")
    assert payload["backend"] == "firecracker_spec"
    assert payload["costs"] == payload["savings"] == [] and payload["worst_saving"] is None
    with pytest.raises(PackSpecError):
        pack.verify.validate_output_payload(payload)
    with pytest.raises(ValidationError, match="guest image digests"):
        verify_paper(paper.model_copy(update={"guest": None}))


@pytest.mark.parametrize("k", range(4))
def test_strassen_recurses_to_scalars(k: int) -> None:
    n = 2**k
    x = [[i * n + j - 3 for j in range(n)] for i in range(n)]
    y = [[i - 2 * j for j in range(n)] for i in range(n)]
    calls: list[tuple[int, int]] = []

    def mul(a: int, b: int) -> int:
        calls.append((a, b))
        return a * b

    expected = [[sum(x[i][m] * y[m][j] for m in range(n)) for j in range(n)] for i in range(n)]
    assert worker.classical(x, y, mul) == expected
    assert len(calls) == 8**k
    calls.clear()
    assert worker.strassen(x, y, mul) == expected
    assert len(calls) == 7**k


@pytest.mark.parametrize("n", [1, 2, 7, 32, 100])
def test_hirschberg_rebuilds_a_longest_subsequence_in_linear_space(n: int) -> None:
    rng = Random(n)
    x, y = ("".join(rng.choices("ACGT", k=n)) for _ in range(2))
    full, linear = worker.CellMeter(), worker.CellMeter()
    expected = worker.lcs_table(x, y, full)
    actual = worker.hirschberg(x, y, linear)
    assert len(actual) == len(expected)
    for part in (actual, expected):
        assert worker.is_subsequence(part, x) and worker.is_subsequence(part, y)
    assert full.peak == (n + 1) ** 2 and linear.peak <= 3 * (n + 1)
    assert full.live == linear.live == 0


def live_cells() -> int:
    """Sum the integer lists that the collector can see, whoever still refers to them."""
    lists = [cast("list[object]", item) for item in gc.get_objects() if type(item) is list]
    return sum(len(item) for item in lists if all(type(cell) is int for cell in item))


def test_reported_cells_match_the_rows_really_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    fill = worker._fill  # pyright: ignore[reportPrivateUsage]
    peak = 0

    def observed(prev: list[int], row: list[int], a: str, y: str) -> None:
        nonlocal peak
        peak = max(peak, live_cells())
        fill(prev, row, a, y)

    monkeypatch.setattr(worker, "_fill", observed)

    def measured(arm: str, seed: int) -> int:
        nonlocal peak
        peak = 0
        cost, _ = worker.measure("cells", arm, seed)
        assert peak == cost
        return peak

    # Frozen objects are invisible to get_objects, so only lists made from here on count.
    gc.collect()
    gc.freeze()
    try:
        for seed in range(16):
            saving = measured("reference", seed) - measured("optimized", seed)
            assert saving >= 16000
    finally:
        gc.unfreeze()


@pytest.mark.parametrize("solve", [worker.lcs_table, worker.hirschberg])
@pytest.mark.parametrize(
    ("x", "y", "length"),
    [("", "A", 0), ("A", "", 0), ("AC", "GT", 0), ("ABCBDAB", "BDCABA", 4), ("AAAA", "AA", 2)],
)
def test_lcs_known_lengths(
    solve: Callable[[str, str, worker.CellMeter], str], x: str, y: str, length: int
) -> None:
    common = solve(x, y, worker.CellMeter())
    assert len(common) == length
    assert worker.is_subsequence(common, x) and worker.is_subsequence(common, y)


def test_kmp_table_is_the_optimized_one_from_the_paper() -> None:
    # Knuth, Morris and Pratt print 0 1 1 0 1 1 0 5 0 1 for this pattern, counting from 1.
    table = worker.kmp_next("abcabcacab", eq)
    assert [entry + 1 for entry in table[:-1]] == [0, 1, 1, 0, 1, 1, 0, 5, 0, 1]


def test_kmp_fixtures_are_diverse_and_match_str_find() -> None:
    fixtures = [pair for seed in range(16) for pair in worker.search_fixtures(seed)]
    assert len(set(fixtures)) == len(fixtures)
    overlapping = False
    for text, pattern in (*fixtures, ("aaaa", "aa"), ("abc", "d"), ("a", "ab")):
        expected = [i for i in range(len(text)) if text.startswith(pattern, i)]
        assert worker.kmp_search(text, pattern, eq) == expected
        assert worker.naive_search(text, pattern, eq) == expected
        gaps = [b - a for a, b in pairwise(expected)]
        overlapping |= any(gap < len(pattern) for gap in gaps)
    assert overlapping


def test_worker_verify_cli_rejects_reps_above_upper_bound() -> None:
    base_claim: dict[str, object] = {
        "backend": "local_isolated",
        "case": "products",
        "baseline": "reference",
        "proposed": "optimized",
        "reps": 16,
        "minimum_saving": 370,
        "tolerance": 0,
        "direction": "lower",
        "invariant": "equal_results",
    }

    def run_raw(raw_json: str) -> subprocess.CompletedProcess[bytes]:
        argv = (sys.executable, "-I", worker.__file__, "verify", raw_json)
        return subprocess.run(argv, capture_output=True)

    # Exact upper bound reps=16 succeeds cleanly.
    ok = run_raw(json.dumps(base_claim))
    assert ok.returncode == 0 and ok.stderr == b""
    ok_payload = json.loads(ok.stdout)
    assert ok_payload["verdict"] == "VERIFIED" and len(ok_payload["savings"]) == 16

    # Direct CLI rejects reps=17 and huge reps fail-closed.
    for bad_reps in (17, 100, 10**6):
        bad = run_raw(json.dumps({**base_claim, "reps": bad_reps}))
        assert bad.returncode != 0 and bad.stdout == b"" and bad.stderr, bad_reps


def test_worker_verify_cli_enforces_strict_bounds_and_json() -> None:
    claim: dict[str, object] = {
        "backend": "local_isolated",
        "case": "products",
        "baseline": "reference",
        "proposed": "optimized",
        "reps": 2,
        "minimum_saving": 370,
        "tolerance": 0,
        "direction": "lower",
        "invariant": "equal_results",
    }

    def run_raw(raw_json: str) -> subprocess.CompletedProcess[bytes]:
        argv = (sys.executable, "-I", worker.__file__, "verify", raw_json)
        return subprocess.run(argv, capture_output=True)

    fault_dicts: tuple[dict[str, object], ...] = (
        {"reps": 17},
        {"reps": -2},
        {"reps": False},
        {"minimum_saving": worker.MAX_SAVING + 1},
        {"minimum_saving": True},
        {"minimum_saving": float("inf")},
        {"minimum_saving": float("-inf")},
        {"tolerance": True},
        {"tolerance": False},
        {"tolerance": float("inf")},
        {"case": "bogus"},
        {"baseline": "bogus"},
        {"proposed": "bogus"},
        {"extra": 1},
        {"doi": ""},
        {"doi": "10.1000/bad\x00"},
        {"doi": "10.1000/bad\x7f"},
        {"doi": "x" * (worker.MAX_METADATA_LEN + 1)},
        {"claim_id": 123},
        # firecracker_spec must still validate every claim field fail-closed.
        {"backend": "firecracker_spec", "case": "bogus"},
        {"backend": "firecracker_spec", "direction": "sideways"},
        {"backend": "firecracker_spec", "baseline": "foo", "proposed": "bar"},
        {"backend": "firecracker_spec", "reps": 17},
    )
    for fault in fault_dicts:
        bad = run_raw(json.dumps({**claim, **fault}))
        assert bad.returncode != 0 and bad.stdout == b"" and bad.stderr, fault

    # Missing case or direction under firecracker_spec must fail closed.
    guest_claim = {**claim, "backend": "firecracker_spec"}
    for dropped in ("case", "direction", "baseline", "proposed"):
        partial = {k: v for k, v in guest_claim.items() if k != dropped}
        bad = run_raw(json.dumps(partial))
        assert bad.returncode != 0 and bad.stdout == b"" and bad.stderr, dropped

    # Strict JSON parser rejects non-objects, duplicate keys, NaN/Inf, and oversized payloads.
    raw_valid = json.dumps(claim)
    dup_key = raw_valid[:-1] + ',"reps":2}'
    nan_extra = raw_valid[:-1] + ',"doi":NaN}'
    oversized = " " * (worker.MAX_CLAIM_JSON_BYTES + 1) + raw_valid
    for raw in ("[]", "null", "42", '"text"', dup_key, nan_extra, oversized):
        bad = run_raw(raw)
        assert bad.returncode != 0 and bad.stdout == b"" and bad.stderr, raw[:64]


@pytest.mark.parametrize(
    "bad_seed",
    [
        "-1",
        "16",
        "17",
        "1000000000",
        "+0",
        " 0",
        "0 ",
        "00",
        "01",
        "0_0",
        "\u0661",
        "abc",
        "",
    ],
)
def test_worker_run_cli_rejects_malformed_or_unbounded_seed(bad_seed: str) -> None:
    argv = (sys.executable, "-I", worker.__file__, "run", "comparisons", "optimized", bad_seed)
    run = subprocess.run(argv, capture_output=True)
    assert run.returncode != 0 and run.stdout == b"" and run.stderr


def test_worker_run_cli_accepts_max_seed_boundary() -> None:
    argv = (
        sys.executable,
        "-I",
        worker.__file__,
        "run",
        "products",
        "optimized",
        str(worker.MAX_SEED),
    )
    run = subprocess.run(argv, capture_output=True)
    assert run.returncode == 0 and run.stderr == b""
    payload = json.loads(run.stdout)
    assert payload["seed"] == worker.MAX_SEED


def test_worker_measure_and_fixtures_reject_bool_and_out_of_bounds_seeds() -> None:
    for bad_seed in (-1, 16, 10**9, True, False):
        with pytest.raises(ValueError, match="seed"):
            worker.measure("products", "reference", bad_seed)
        with pytest.raises(ValueError, match="seed"):
            worker.search_fixtures(bad_seed)


def test_worker_judge_enforces_explicit_bounds_and_rejects_bools() -> None:
    valid_pair = [(10, [1]), (4, [1])]
    # Oversized runs (> 2 * MAX_REPS) and incomplete runs.
    with pytest.raises(ValueError, match="pairs"):
        worker.judge([], "lower", 1, 0)
    with pytest.raises(ValueError, match="pairs"):
        worker.judge([(10, [1])], "lower", 1, 0)
    with pytest.raises(ValueError, match="pairs"):
        worker.judge(valid_pair * (worker.MAX_REPS + 1), "lower", 1, 0)

    # Unknown direction raises ValueError, not KeyError.
    with pytest.raises(ValueError, match="direction"):
        worker.judge(valid_pair, "sideways", 1, 0)

    # Bool, float, NaN, and out-of-range thresholds.
    for bad_min in (0, -1, worker.MAX_SAVING + 1, True, False):
        with pytest.raises(ValueError, match="minimum_saving"):
            worker.judge(valid_pair, "lower", bad_min, 0)
    with pytest.raises(ValueError, match="minimum_saving"):
        worker.judge(valid_pair, "lower", cast("int", float("nan")), 0)
    for bad_tol in (-1, 6, True, False):
        with pytest.raises(ValueError, match="tolerance"):
            worker.judge(valid_pair, "lower", 6, bad_tol)

    # Bool or out-of-range costs and bool/oversized result items (True must never equal 1).
    bad_run_cases: tuple[list[tuple[int, list[int]]], ...] = (
        [(True, [1]), (4, [1])],
        [(0, [1]), (4, [1])],
        [(worker.MAX_COST + 1, [1]), (4, [1])],
        [(10, [True]), (4, [1])],
        [(10, []), (4, [])],
        [(10, [0] * (worker.MAX_RESULT_LEN + 1)), (4, [0] * (worker.MAX_RESULT_LEN + 1))],
        [(10, [worker.MAX_RESULT_ABS + 1]), (4, [worker.MAX_RESULT_ABS + 1])],
        [(10, [-worker.MAX_RESULT_ABS - 1]), (4, [-worker.MAX_RESULT_ABS - 1])],
    )
    for bad_runs in bad_run_cases:
        with pytest.raises(ValueError):
            worker.judge(bad_runs, "lower", 1, 0)


def test_worker_algorithm_bounds_and_cell_meter_fail_closed() -> None:
    def mul(a: int, b: int) -> int:
        return a * b

    # Matrix bounds: empty, non-rectangular, odd order for Strassen, oversized, bool entry.
    bad_matrix_cases: tuple[tuple[list[list[int]], list[list[int]]], ...] = (
        ([], []),
        ([[1, 2], [3]], [[1, 2], [3, 4]]),
        ([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        ([[True]], [[1]]),
    )
    for bad_a, bad_b in bad_matrix_cases:
        with pytest.raises(ValueError):
            worker.strassen(bad_a, bad_b, mul)

    oversized_matrix = [[0] * (worker.MAX_MATRIX_ORDER + 1)] * (worker.MAX_MATRIX_ORDER + 1)
    with pytest.raises(ValueError, match="out of bounds"):
        worker.classical(oversized_matrix, oversized_matrix, mul)
    with pytest.raises(ValueError, match="incompatible"):
        worker.classical([[1, 2]], [[1, 2]], mul)

    # CellMeter bounds and underflow protection.
    meter = worker.CellMeter()
    for bad_r, bad_c in (
        (0, 1),
        (1, 0),
        (-1, 2),
        (True, 2),
        (2, False),
        (worker.MAX_LCS_LEN + 2, 1),
    ):
        with pytest.raises(ValueError):
            meter.table(bad_r, bad_c)
    with pytest.raises(ValueError, match="underflow"):
        meter.free([0, 0])
    meter.table(worker.MAX_LCS_LEN + 1, worker.MAX_LCS_LEN + 1)
    with pytest.raises(ValueError, match="budget"):
        meter.table(1, 1)

    # LCS and KMP sequence length bounds.
    too_long_lcs = "A" * (worker.MAX_LCS_LEN + 1)
    for fn in (worker.lcs_table, worker.lcs_row, worker.hirschberg):
        with pytest.raises(ValueError, match="out of bounds"):
            fn(too_long_lcs, "A", worker.CellMeter())
    with pytest.raises(ValueError, match="out of bounds"):
        worker.is_subsequence("A", too_long_lcs)

    with pytest.raises(ValueError, match="pattern"):
        worker.kmp_next("", eq)
    with pytest.raises(ValueError, match="pattern"):
        worker.kmp_search("abc", "", eq)
    with pytest.raises(ValueError, match="pattern"):
        worker.naive_search("abc", "", eq)
    with pytest.raises(ValueError, match="pattern"):
        worker.kmp_search("abc", "a" * (worker.MAX_SEARCH_PATTERN_LEN + 1), eq)
    with pytest.raises(ValueError, match="text"):
        worker.kmp_search("a" * (worker.MAX_SEARCH_TEXT_LEN + 1), "a", eq)
    with pytest.raises(ValueError, match="text"):
        worker.naive_search("a" * (worker.MAX_SEARCH_TEXT_LEN + 1), "a", eq)


def test_verifier_tigerstyle_bounds_and_fail_closed_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paper = PAPERS[0]
    claim = paper.claims[0]
    plan = compile_claim_to_pack_spec(paper, claim)

    # Evidence upper bounds: seed <= MAX_SEED and result item magnitude <= MAX_RESULT_ABS.
    with pytest.raises(ValidationError):
        verifier.Evidence.model_validate(
            {
                "seed": worker.MAX_SEED + 1,
                "arm": "reference",
                "cost": 10,
                "case": "products",
                "result": (1,),
            }
        )
    with pytest.raises(ValidationError):
        verifier.Evidence.model_validate(
            {
                "seed": 0,
                "arm": "reference",
                "cost": 10,
                "case": "products",
                "result": (worker.MAX_RESULT_ABS + 1,),
            }
        )

    # parse_evidence enforces stdout size and seed bounds directly.
    good_raw = worker.artifact("products", "reference", 0)
    with pytest.raises(ValueError, match="too large"):
        verifier.parse_evidence(
            good_raw + b" " * verifier.MAX_STDOUT_BYTES, plan.runs[0], "products", "reference", 0
        )
    for bad_seed in (-1, worker.MAX_SEED + 1, True):
        with pytest.raises(ValueError, match="seed"):
            verifier.parse_evidence(good_raw, plan.runs[0], "products", "reference", bad_seed)

    # verify_paper must reject empty claims even when bypassed via model_copy.
    with pytest.raises(ValidationError):
        verify_paper(paper.model_copy(update={"claims": ()}))

    # PaperSpec.registration fails closed with ValueError instead of StopIteration.
    with pytest.raises(ValueError, match="unknown benchmark_id"):
        paper.model_copy(update={"benchmark_id": "unknown"}).registration()

    # verify_paper_claim rejects out-of-range and bool run timeouts without running workers.
    for bad_timeout in (verifier.PACK_TIMEOUT_SECONDS + 1, True):
        bad_run = plan.runs[0].model_copy(update={"timeout_seconds": bad_timeout})
        bad_plan = plan.model_copy(update={"runs": (bad_run, *plan.runs[1:])})

        def compile_bad_timeout(
            *args: object, _plan: verifier.ExecutionPlan = bad_plan
        ) -> verifier.ExecutionPlan:
            return _plan

        monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", compile_bad_timeout)
        (receipt,) = verify_paper(paper)
        assert (receipt.verdict, receipt.error) == ("EXECUTION_ERROR", "invalid run timeout")
        assert receipt.runs == ()

    # verify_paper_claim rejects 1-element interpreter command without running workers.
    short_cmd = plan.runs[0].model_copy(update={"command": ("python3",)})
    short_plan = plan.model_copy(update={"runs": (short_cmd, *plan.runs[1:])})

    def compile_short(*args: object) -> verifier.ExecutionPlan:
        return short_plan

    monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", compile_short)
    (receipt,) = verify_paper(paper)
    assert (receipt.verdict, receipt.error) == ("EXECUTION_ERROR", "unexpected interpreter")
    assert receipt.runs == ()

    # verify_paper_claim fails closed if firecracker_spec plan is missing guest manifest.
    g_paper = guest_paper(tmp_path)
    g_plan = compile_claim_to_pack_spec(g_paper, g_paper.claims[0]).model_copy(
        update={"guest": None}
    )

    def compile_no_guest(*args: object) -> verifier.ExecutionPlan:
        return g_plan

    monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", compile_no_guest)
    (g_receipt,) = verify_paper(g_paper)
    assert (g_receipt.verdict, g_receipt.error) == ("EXECUTION_ERROR", "missing guest plan")

    # Model-level bounds on PaperClaim, ClaimCheckSpec, and ClaimVerificationReceipt.
    with pytest.raises(ValidationError):
        verifier.PaperClaim.model_validate(
            {"claim_id": "too-many", "check": claim.check, "reps": worker.MAX_REPS + 1}
        )
    with pytest.raises(ValidationError):
        verifier.PaperClaim.model_validate(
            {"claim_id": "bool-reps", "check": claim.check, "reps": True}
        )
    with pytest.raises(ValidationError):
        ClaimCheckSpec.model_validate(
            {"metric": "products", "minimum_saving": worker.MAX_SAVING + 1}
        )
    with pytest.raises(ValidationError):
        ClaimCheckSpec.model_validate(
            {"metric": "products", "minimum_saving": 100, "tolerance": True}
        )
    with pytest.raises(ValidationError):
        verifier.ClaimVerificationReceipt.model_validate(
            g_receipt.model_copy(
                update={"run_timeout_seconds": verifier.PACK_TIMEOUT_SECONDS + 1}
            ).model_dump()
        )
    with pytest.raises(ValidationError):
        verifier.ClaimVerificationReceipt.model_validate(
            g_receipt.model_copy(update={"pack_sha256": "not-hex"}).model_dump()
        )
