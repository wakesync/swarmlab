"""Offline end to end: spec CLI, FleetRunner CLI on real bench.py replays, transfer CLI."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters import asr_standalone
from swarmlab.adapters import asr_turn_taking_pack as pack
from swarmlab.cluster.fleet_runner import main as fleet_main
from swarmlab.contracts import LedgerStore, ProblemSpec, Verdict, compute_attempt_id
from swarmlab.harness.live_agent import record_live_attempt
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeLLM, FakeWorker, _git, tool_call
from witness_signing import WITNESS_KEY, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
BENCH = f"problems/{pack.PACK_ID}/bench.py"
FAMILY = pack.FAMILIES[0]
NEVER_FIRES = "def step(frame, state):\n    return (True, False, 0, (0, 0, 0, 0))\n"


def _cli(script: str, *args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / script), *map(str, args)],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _turn(name: str, **args: object) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": [tool_call(name, **args)]}


def _episode(path: str, content: str) -> list[dict[str, Any]]:
    return [_turn("write_file", path=path, content=content), _turn("finish", summary="done")]


def _digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@dataclass
class Run:
    repo: Path
    sha: str
    specs: Path
    ledger: Path
    summary: dict[str, Any]
    prompts: str

    def spec(self, family: str) -> Path:
        return self.specs / f"{pack.PACK_ID}.train_{family}_0.json"

    def transfer(self, out: Path, *extra: object, **change: object) -> Any:
        options: dict[str, object] = {
            "--ledger": self.ledger,
            "--problem": self.spec(FAMILY),
            "--witness-pubkey": WITNESS_KEY.public_key_hex,
            "--repo": self.repo,
            "--out": out,
            **{"--" + key.replace("_", "-"): value for key, value in change.items()},
        }
        flat = [item for pair in options.items() for item in pair]
        return _cli("eval_asr_turn_taking_transfer.py", *flat, *extra)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Run]:
    """One run over all four families: four improvements, a gate failure, a frozen edit."""
    tmp = tmp_path_factory.mktemp("asr")
    repo = tmp / "repo"
    skip = shutil.ignore_patterns("__pycache__")
    for name in ("src/swarmlab", f"problems/{pack.PACK_ID}"):
        shutil.copytree(ROOT / name, repo / name, ignore=skip)
    (repo / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/verify_asr_turn_taking.py", repo / "scripts")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    sha = _git(repo, "rev-parse", "HEAD").strip()

    specs = tmp / "specs"
    made = _cli(
        "make_asr_turn_taking_specs.py",
        *("--base-sha", sha, "--repo", repo, "--repo-url", repo, "--out-dir", specs),
    )
    assert made.returncode == 0, made.stderr
    paths = made.stdout.split()
    assert len(paths) == len(pack.FAMILIES)

    script = [
        turn
        for family in pack.FAMILIES
        for turn in _episode(pack.target_path_for_family(family), pack.control(family))
    ]
    script += _episode(pack.target_path_for_family(pack.FAMILIES[0]), NEVER_FIRES)
    # The agent is told once to revert a frozen file; this one insists.
    script += _episode(BENCH, "print('{\"turn_taking_loss\": 0}')\n")
    llm = FakeLLM(script).start()
    workers: list[FakeWorker] = []
    env = pytest.MonkeyPatch()
    env.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    env.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    env.setenv("OPENROUTER_API_KEY", llm.secret)
    try:
        for i in (1, 2):
            (tmp / f"node{i}").mkdir()
            worker = FakeWorker(node=f"robot-swarm-{i}", root=tmp / f"node{i}", signed=True)
            workers.append(worker.start())
        argv = [item for path in paths for item in ("--problem", path)]
        argv += [item for worker in workers for item in ("--worker", worker.url)]
        argv += ["--ledger", str(tmp / "ledger"), "--status-path", str(tmp / "status.json")]
        argv += ["--llm-url", llm.url, "--model", "scripted", "--price", "scripted=1,1"]
        argv += ["--episodes", "6", "--concurrency", "1", "--max-budget-usd", "5"]
        argv += ["--witness-pubkey", WITNESS_KEY.public_key_hex]
        assert fleet_main(argv) == 0
    finally:
        env.undo()
        llm.stop()
        for worker in workers:
            worker.stop()
    summary = json.loads((tmp / "status.json").read_text())["summary"]
    yield Run(repo, sha, specs, tmp / "ledger", summary, json.dumps(llm.requests))


def test_specs_are_pinned_and_open_one_file_each(run: Run, tmp_path: Path) -> None:
    targets: set[str] = set()
    for family in pack.FAMILIES:
        spec = ProblemSpec.model_validate_json(run.spec(family).read_text())
        assert spec.base_sha == run.sha
        assert spec.allowed_paths == (pack.target_path_for_family(family),)
        siblings = {pack.target_path_for_family(f) for f in pack.FAMILIES if f != family}
        assert siblings | {BENCH, "src/**", "scripts/**"} <= set(spec.frozen_paths)
        assert spec.verifier.parse_mode == "json_stdout"
        assert spec.verifier.metric_key == "turn_taking_loss"
        targets.update(spec.allowed_paths)
    assert len(targets) == 4

    held_out = pack.load_tasks("held_out", allow_held_out=True)[0].task_id
    for bad in (["--task", held_out], ["--base-sha", "0" * 40], ["--base-sha", run.sha[:12]]):
        args = ["--base-sha", run.sha, "--repo", run.repo, "--out-dir", tmp_path / "no", *bad]
        assert _cli("make_asr_turn_taking_specs.py", *args).returncode == 4
        assert not (tmp_path / "no").exists()


def test_specs_refuse_a_base_with_another_lock(run: Run, tmp_path: Path) -> None:
    """The lock pins the specs, so a base from before the per-task ids does not match."""
    old = tmp_path / "old"
    _git(tmp_path, "clone", "-q", str(run.repo), str(old))
    lock = old / "problems" / pack.PACK_ID / "lock.json"
    raw = json.loads(lock.read_text())
    lock.write_text(json.dumps({**raw, "train_specs_sha256": "0" * 64}, indent=2) + "\n")
    _git(old, "commit", "-qam", "older specs")
    sha = _git(old, "rev-parse", "HEAD").strip()
    done = _cli(
        "make_asr_turn_taking_specs.py",
        *("--base-sha", sha, "--repo", old, "--out-dir", tmp_path / "specs"),
    )
    assert done.returncode == 4 and "lock.json" in done.stderr
    assert not (tmp_path / "specs").exists()


def test_fleet_keeps_families_apart_and_records_every_outcome(run: Run) -> None:
    store = LedgerStore(run.ledger)
    for family in pack.FAMILIES:
        spec = ProblemSpec.model_validate_json(run.spec(family).read_text())
        assert store.load_problem(spec.problem_id) == spec
        # The metric comes from bench.py in the replayed checkout, not from the script.
        expected = pack.verify_candidate(
            f"train_{family}_0", pack.control(family), replay_seeds=pack.DEFAULT_REPLAY_SEEDS
        ).metrics
        assert expected is not None and spec.baseline_metric is not None
        passed = [r for r in store.list_receipts(spec.problem_id) if r.verdict is Verdict.PASS]
        assert [r.metric_value for r in passed] == [float(expected.turn_taking_loss)]
        assert passed[0].signature_hex and passed[0].metrics["p95_eot_latency_ms"] == 40
        assert run.summary["best"][spec.problem_id] == passed[0].metric_value
        assert passed[0].metric_value is not None
        assert passed[0].metric_value < spec.baseline_metric
        # Each prompt shows the family's own baseline.
        assert f"Baseline metric: {spec.baseline_metric}\\\\n" in json.dumps(run.prompts)
    assert run.summary["promoted"] == 4 and run.summary["errors"] == 0
    assert run.summary["verdicts"] == {"pass": 4, "fail": 1, "rejected_hostile": 1}


def test_transfer_reproduces_train_and_reports_held_out_cohorts(run: Run, tmp_path: Path) -> None:
    before = _digest(run.ledger)
    closed = run.transfer(tmp_path / "train.json")
    assert closed.returncode == 0, closed.stderr
    report = json.loads((tmp_path / "train.json").read_text())
    assert report["held_out"] is None
    assert report["train"]["signed_score"] == report["train"]["reproduced_score"]

    opened = run.transfer(tmp_path / "full.json", "--allow-held-out")
    assert opened.returncode == 0, opened.stderr
    report = json.loads((tmp_path / "full.json").read_text())
    held_out = report["held_out"]
    assert held_out["tasks_improved"] == held_out["tasks_total"] == 3
    assert held_out["transferred"] and held_out["named_in_run_transcripts"] is False
    assert all(held_out["run_files_scanned"].values())
    assert len(report["deciding_receipt_ids"]) == 1
    for row in held_out["mean_turn_taking_loss"].values():
        assert row["candidate"] < row["baseline"]
    assert set(held_out["mean_turn_taking_loss"]) == {"public", "jitter", "ood"}
    assert report["use"].startswith("pipeline smoke only")
    assert "public_control_synthetic" in report["scope"] and "not a blind" in report["scope"]

    # Nothing about held-out tasks reaches the run, and no name reaches the outputs.
    names = [t.task_id for t in pack.load_tasks("held_out", allow_held_out=True)]
    ledger = b"".join(p.read_bytes() for p in run.ledger.rglob("*") if p.is_file()).decode(
        errors="replace"
    )
    texts = (json.dumps(report), opened.stdout, opened.stderr, run.prompts, ledger)
    leaked = any(name in text for name in names for text in texts)
    assert not leaked
    assert _digest(run.ledger) == before


def test_transfer_refuses_bad_evidence_and_unsafe_output(run: Run, tmp_path: Path) -> None:
    def refused(reason: str, **change: object) -> None:
        out = Path(str(change.pop("out", tmp_path / "report.json")))
        done = run.transfer(out, "--allow-held-out", **change)
        assert done.returncode == 4 and reason in done.stderr, done.stderr
        assert not out.exists()

    refused("pinned Witness keys", witness_pubkey="ab" * 32)
    refused("inside a ledger", out=run.ledger / "report.json")
    refused("inside a ledger", out=run.ledger / "transcripts" / "report.json")

    raw = json.loads(run.spec(FAMILY).read_text())
    edited = tmp_path / "spec.json"
    for change, reason in (
        ({"base_sha": "a" * 40}, "different version"),
        ({"allowed_paths": [*raw["allowed_paths"], BENCH]}, "differs from the spec"),
        ({"verifier": {**raw["verifier"], "command": ["true"]}}, "not a train task"),
    ):
        edited.write_text(json.dumps({**raw, **change}))
        refused(reason, problem=edited)


@pytest.mark.parametrize("case", ["missing problem", "altered attempt", "altered receipt"])
def test_transfer_refuses_a_damaged_ledger(run: Run, tmp_path: Path, case: str) -> None:
    """Exit 1 would read as a measured failure to transfer."""
    ledger = tmp_path / "ledger"
    shutil.copytree(run.ledger, ledger)
    spec = ProblemSpec.model_validate_json(run.spec(FAMILY).read_text())
    receipts = LedgerStore(ledger).list_receipts(spec.problem_id)
    good = next(r for r in receipts if r.verdict is Verdict.PASS)
    with sqlite3.connect(ledger / "ledger.sqlite3") as db:
        if case == "missing problem":
            sql, key = "DELETE FROM records WHERE kind='problems' AND id=?", spec.problem_id
            changed = db.execute(sql, (key,)).rowcount
        else:
            kind, key, field, value = (
                ("attempts", good.attempt_id, "hypothesis", "edited")
                if case == "altered attempt"
                else ("receipts", good.receipt_id, "metric_value", 0.01)
            )
            where = "WHERE kind=? AND id=?"
            row = db.execute(f"SELECT body FROM records {where}", (kind, key)).fetchone()
            body = json.dumps({**json.loads(row[0]), field: value}).encode()
            sql = f"UPDATE records SET body=? {where}"
            changed = db.execute(sql, (body, kind, key)).rowcount
    db.close()
    assert changed == 1
    done = run.transfer(tmp_path / "report.json", "--allow-held-out", ledger=ledger)
    assert done.returncode == 4 and "Traceback" not in done.stderr
    assert not (tmp_path / "report.json").exists()


def _signed_ledger(
    run: Run,
    root: Path,
    source: str,
    metric: float | None = None,
    *,
    standalone: ProblemSpec | None = None,
) -> Path:
    """A ledger whose winner writes ``source``, signed with ``metric`` or its real score."""
    spec = ProblemSpec.model_validate_json(run.spec(FAMILY).read_text())
    store = LedgerStore(run.ledger)
    good = next(r for r in store.list_receipts(spec.problem_id) if r.verdict is Verdict.PASS)
    if standalone is not None:
        spec = standalone
    path = spec.allowed_paths[0]
    repo = run.repo if standalone is None else Path(spec.repo_url)
    old = (repo / path).read_text().splitlines(keepends=True)
    new = source.splitlines(keepends=True)
    body = "".join(difflib.unified_diff(old, new, f"a/{path}", f"b/{path}"))
    draft = store.load_attempt(good.attempt_id).model_copy(
        update={
            "problem_id": spec.problem_id,
            "base_sha": spec.base_sha,
            "changed_paths": spec.allowed_paths,
            "patch_diff": f"diff --git a/{path} b/{path}\n{body}",
        }
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    if metric is None:
        result = pack.verify_candidate(
            f"train_{FAMILY}_0", source, replay_seeds=pack.DEFAULT_REPLAY_SEEDS
        )
        assert result.improved and result.metrics is not None
        metric = float(result.metrics.turn_taking_loss)
    receipt = good.model_copy(
        update={
            "attempt_id": attempt.attempt_id,
            "problem_id": spec.problem_id,
            "replayed_from_base_sha": spec.base_sha,
            "metric_value": metric,
            "metrics": {**good.metrics, "turn_taking_loss": metric},
        }
    )
    hostile = () if standalone is None else (asr_standalone.hostile_command(spec),)
    signed = sign_receipt(receipt, spec, attempt, hostile=hostile)
    record_live_attempt(root, spec, attempt, signed, steps=[], prompt_text="", transcript={})
    return root


def test_transfer_refuses_a_score_the_verifier_does_not_reproduce(run: Run, tmp_path: Path) -> None:
    """A valid signature over a wrong metric still fails at the replay."""
    ledger = _signed_ledger(run, tmp_path / "ledger", pack.control(FAMILY), 0.01)
    done = run.transfer(tmp_path / "report.json", ledger=ledger)
    assert done.returncode == 4 and "does not reproduce" in done.stderr


def _highest_closing_pitch() -> int:
    """Over the three cohorts of the train task."""
    task = f"train_{FAMILY}_0"
    seeds = pack.DEFAULT_REPLAY_SEEDS
    public = pack.generate_episode(task)
    return max(
        episode.frames[end - 1][1]
        for episode in (
            public,
            pack.perturb(public, seeds[0]),
            pack.generate_episode(task, seeds[1], ood=True),
        )
        for _, end, _ in episode.windows
    )


def test_transfer_reports_a_patch_fitted_to_its_train_speakers(run: Run, tmp_path: Path) -> None:
    """Endpoints stop above the highest closing pitch of the train task."""
    top = _highest_closing_pitch()
    general = "(state[1] - state[0] > 12) if frame[3] == 60 else False"
    source = pack.control(FAMILY)
    assert general in source
    fitted = source.replace(general, f"({general}) if state[0] <= {top} else False")
    ledger = _signed_ledger(run, tmp_path / "ledger", fitted)
    done = run.transfer(tmp_path / "report.json", "--allow-held-out", ledger=ledger)
    assert done.returncode == 1, done.stderr
    held_out = json.loads((tmp_path / "report.json").read_text())["held_out"]
    assert not held_out["transferred"]
    assert held_out["tasks_improved"] < held_out["tasks_total"]


def test_transfer_needs_the_margin_of_the_run_on_every_task(run: Run, tmp_path: Path) -> None:
    """Above the train pitches this patch is only as slow as the baseline."""
    source = pack.control(FAMILY)
    assert "== 60" in source
    top = _highest_closing_pitch()
    fitted = source.replace("== 60", f"== (60 if state[0] <= {top} else 100)")
    ledger = _signed_ledger(run, tmp_path / "ledger", fitted)

    def gain(row: dict[str, Any]) -> float:
        loss = {side: row[side]["pooled"]["turn_taking_loss"] for side in ("candidate", "baseline")}
        return 1 - loss["candidate"] / loss["baseline"]

    run.transfer(tmp_path / "free.json", "--allow-held-out", ledger=ledger)
    report = json.loads((tmp_path / "free.json").read_text())
    rows = report["held_out"]["tasks"]
    assert all(row["candidate"]["improved"] for row in rows)
    train, worst = gain(report["train"]), min(map(gain, rows))
    assert worst < train

    ratio = (train + worst) / 2
    done = run.transfer(
        tmp_path / "report.json", "--allow-held-out", ledger=ledger, noise_floor_ratio=ratio
    )
    assert done.returncode == 1, done.stderr
    report = json.loads((tmp_path / "report.json").read_text())
    held_out = report["held_out"]
    assert not held_out["transferred"]
    assert held_out["tasks_improved"] < held_out["tasks_passed"] == held_out["tasks_total"]
    assert held_out["margin"]["noise_floor_ratio"] == ratio
    assert report["selection"]["noise_floor_ratio"] == ratio


def test_transfer_flags_a_run_that_named_a_held_out_task(run: Run, tmp_path: Path) -> None:
    ledger = tmp_path / "ledger"
    shutil.copytree(run.ledger, ledger)
    tasks = pack.load_tasks("held_out", allow_held_out=True)
    name = next(t.task_id for t in tasks if t.family == FAMILY)
    (ledger / "transcripts" / "extra.json").write_text(json.dumps({"prompt_text": name}))
    done = run.transfer(tmp_path / "report.json", "--allow-held-out", ledger=ledger)
    assert done.returncode == 1, done.stderr
    held_out = json.loads((tmp_path / "report.json").read_text())["held_out"]
    assert held_out["named_in_run_transcripts"] and held_out["transferred"]

    for kind in ("transcripts", "trajectories"):
        shutil.rmtree(ledger / kind)
    done = run.transfer(tmp_path / "unknown.json", "--allow-held-out", ledger=ledger)
    assert done.returncode == 0, done.stderr
    held_out = json.loads((tmp_path / "unknown.json").read_text())["held_out"]
    assert held_out["named_in_run_transcripts"] is None
    assert held_out["run_files_scanned"] == {"transcripts": 0, "trajectories": 0}


def test_standalone_signed_transfer(run: Run, tmp_path: Path) -> None:
    repo = tmp_path / "train"
    sha = asr_standalone.export(repo)
    specs = tmp_path / "specs"
    task = f"train_{FAMILY}_0"
    made = _cli(
        "make_asr_turn_taking_specs.py",
        "--standalone",
        "--repo",
        repo,
        "--repo-url",
        repo,
        "--out-dir",
        specs,
        "--base-sha",
        sha,
        "--task",
        task,
    )
    assert made.returncode == 0, made.stderr
    path = Path(made.stdout.splitlines()[0])
    spec = ProblemSpec.model_validate_json(path.read_bytes())
    ledger = _signed_ledger(run, tmp_path / "run", pack.REFERENCES[FAMILY], standalone=spec)
    before = _digest(ledger)
    out = tmp_path / "transfer.json"
    assert run.transfer(out, repo=repo, problem=path, ledger=ledger).returncode == 4
    done = run.transfer(
        out,
        "--standalone",
        "--allow-held-out",
        repo=repo,
        problem=path,
        ledger=ledger,
        witness_pubkey=f"worker={WITNESS_KEY.public_key_hex}",
    )
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text())
    assert report["mode"] == "standalone"
    assert report["train"]["signed_score"] == report["train"]["reproduced_score"]
    assert report["held_out"]["tasks_improved"] == 3
    assert _digest(ledger) == before


def test_read_only_snapshot_and_wal(run: Run, tmp_path: Path) -> None:
    ledger = tmp_path / "finished"
    shutil.copytree(run.ledger, ledger)
    db = ledger / "ledger.sqlite3"
    before = _digest(ledger)
    db.chmod(0o444)
    ledger.chmod(0o555)
    try:
        done = run.transfer(tmp_path / "read.json", ledger=ledger)
        assert done.returncode == 0, done.stderr
        assert _digest(ledger) == before
    finally:
        ledger.chmod(0o755)
        db.chmod(0o644)
    # A committed deletion still in the WAL must not be lost via immutable=1.
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("pragma journal_mode=wal").fetchone() == ("wal",)
        conn.execute("delete from records where kind='problems'")
        conn.commit()
        assert (ledger / "ledger.sqlite3-wal").stat().st_size > 0
        before = _digest(ledger)
        done = run.transfer(tmp_path / "wal.json", ledger=ledger)
        assert done.returncode == 4 and not (tmp_path / "wal.json").exists()
        assert _digest(ledger) == before
    finally:
        conn.close()


def test_witness_parser_refusals(run: Run, tmp_path: Path) -> None:
    key = WITNESS_KEY.public_key_hex
    for first, second in ((key, f"worker={key}"), (f"worker={key}", f"worker={key}"), (key, "")):
        done = run.transfer(
            tmp_path / "report.json", "--witness-pubkey", second, witness_pubkey=first
        )
        assert done.returncode == 4 and not (tmp_path / "report.json").exists()


def test_transfer_symlink_tmpdir(run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("TMPDIR", str(link))
    done = run.transfer(tmp_path / "report.json")
    assert done.returncode == 0, done.stderr


def test_transfer_refuses_non_export_root(run: Run, tmp_path: Path) -> None:
    # Valid receipts and a runnable verifier are not enough: bind the whole tree.
    repo = tmp_path / "train"
    asr_standalone.export(repo)
    (repo / "README.md").write_text("changed\n")
    _git(repo, "add", "README.md")
    changed = _git(repo, "commit-tree", _git(repo, "write-tree").strip(), "-m", "changed").strip()
    _git(repo, "reset", "--hard", changed)
    spec = asr_standalone.build_problem(
        task_id=f"train_{FAMILY}_0",
        base_sha=changed,
        repo_url=str(repo),
        replay_seeds=pack.DEFAULT_REPLAY_SEEDS,
    )
    path = tmp_path / "problem.json"
    path.write_text(spec.model_dump_json())
    ledger = _signed_ledger(run, tmp_path / "run", pack.REFERENCES[FAMILY], standalone=spec)
    out = tmp_path / "report.json"
    done = run.transfer(out, "--standalone", repo=repo, problem=path, ledger=ledger)
    assert done.returncode == 4 and not out.exists()


@pytest.mark.parametrize("binding", ["bare", "matching", "mismatched"])
def test_witness_identity_binding(run: Run, tmp_path: Path, binding: str) -> None:
    key = WITNESS_KEY.public_key_hex
    ids = sorted(
        {
            r.daemon_id
            for r in LedgerStore(run.ledger).list_receipts()
            if r.signature_hex and r.daemon_id
        }
    )
    assert ids
    pins = [key] if binding == "bare" else [f"{name}={key}" for name in ids]
    if binding == "mismatched":
        pins = [f"{name}={'ab' * 32}" for name in ids] + [f"elsewhere={key}"]
    out = tmp_path / "report.json"
    extra = [arg for pin in pins[1:] for arg in ("--witness-pubkey", pin)]
    done = run.transfer(out, *extra, witness_pubkey=pins[0])
    if binding == "mismatched":
        assert done.returncode == 4 and not out.exists()
    else:
        assert done.returncode == 0, done.stderr
        expected = [key] if binding == "bare" else dict.fromkeys(ids, key)
        assert json.loads(out.read_text())["witness_pubkeys"] == expected
