"""Acceptance tests for hash-bound review, batching, publishing and run metrics."""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from math import isclose
from pathlib import Path
from types import SimpleNamespace

import pytest

from swarmlab.cluster import ticket_batch, ticket_git, ticket_metrics, ticket_publisher
from swarmlab.cluster import ticket_review as tr
from swarmlab.cluster.ticket_batch import (
    Batch,
    BatchBuilder,
    BatchStatus,
    BatchVerdict,
    current_batches,
)
from swarmlab.cluster.ticket_git import GitError, commit_patches, fetch_main_head, landed_in
from swarmlab.cluster.ticket_metrics import ExternalSpend, Revert, build_report, render_report
from swarmlab.cluster.ticket_publisher import (
    GhPullRequests,
    PublishError,
    PublishStatus,
    TicketPublisher,
    validate_branch,
)
from swarmlab.cluster.ticket_review import (
    ApprovalError,
    Candidate,
    Family,
    ReviewApproval,
    Reviewer,
    ReviewStatus,
    TicketReviewer,
)
from swarmlab.cluster.ticket_store import Entry, State, TicketStore
from swarmlab.contracts.models import ModelInfo, SandboxKind
from swarmlab.contracts.work_ticket import (
    ProofRule,
    TicketBudget,
    TicketKind,
    TicketProof,
    TicketRisk,
    TicketStop,
    WorkTicket,
)
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatCompletion,
    LLMClientError,
    LLMUsage,
    ModelPricing,
)
from swarmlab.sandbox.ticket_checker import TicketCheckResult, TicketCheckStatus

ROOT = Path(__file__).resolve().parents[1]
WRITER = "deepseek-v4.1"
OPUS, ASTRA, NEON = "claude-opus-5-6", "gpt-6.3-astra", "gemini-4-neon"
APPROVE = '{"verdict": "approve", "findings": []}'
REJECT = json.dumps(
    {
        "verdict": "request_changes",
        "findings": [{"summary": "off by one", "path": "src/m1.py:1"}, {"summary": "vague"}],
    }
)
FAKE_KEY = "AK" + "IA" + "ABCDEFGHIJKLMNOP"


def git(repo: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    return subprocess.check_output(("git", *identity, *args), cwd=repo, text=True).strip()


def test_modules_come_from_this_checkout() -> None:
    for module in (tr, ticket_batch, ticket_git, ticket_metrics, ticket_publisher):
        assert module.__file__ and Path(module.__file__).is_relative_to(ROOT / "src")


class FakeClient:
    """Replays replies. ``served`` is the model name the provider reports."""

    def __init__(self, model: str, *replies: str | Exception, served: str = "", usd: float = 0.01):
        self.model_info = ModelInfo(family="x", model_name=model, inference_mode="api")
        self.replies = list(replies) or [APPROVE] * 20
        self.served = served or model
        self.usd = usd
        self.prompts: list[str] = []
        self.on_call: Callable[[], None] = lambda: None

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        del tools, budget
        self.on_call()
        self.prompts.append(json.dumps([dict(m) for m in messages]))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = LLMUsage(10, 10, 20, self.usd, "pricing")
        return ChatCompletion(reply, (), usage, "stop", 1, self.served)


def reviewer(client: FakeClient) -> Reviewer:
    return Reviewer(client, ModelPricing(1.0, 1.0))


class FakePRs:
    def __init__(self) -> None:
        self.opened: dict[str, tuple[str, str]] = {}

    def find(self, branch: str) -> str | None:
        return f"https://example.invalid/{branch}" if branch in self.opened else None

    def create(self, branch: str, title: str, body: str) -> str:
        assert branch not in self.opened
        self.opened[branch] = (title, body)
        return f"https://example.invalid/{branch}"


@dataclass
class ContentVerifier:
    """Fails when any forbidden set of strings is present in the checkout together."""

    bad: tuple[frozenset[str], ...] = ()
    seen: list[tuple[str, ...]] = field(default_factory=list[tuple[str, ...]])
    before: Callable[[], None] = lambda: None
    infrastructure: bool = False

    def verify(self, checkout: Path, head_sha: str, tickets: Sequence[WorkTicket]) -> BatchVerdict:
        self.before()
        assert git(checkout, "rev-parse", "HEAD") == head_sha
        self.seen.append(tuple(t.id for t in tickets))
        if self.infrastructure:
            return BatchVerdict(False, "runner lost", infrastructure=True)
        text = "".join(p.read_text() for p in sorted((checkout / "src").iterdir()))
        failed = [group for group in self.bad if all(word in text for word in group)]
        return BatchVerdict(not failed, f"tests/test_all.py failed, key {FAKE_KEY}")


def patch_for(number: int, new: str, old: str = "0") -> str:
    path = f"src/m{number}.py"
    return (
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
        f"@@ -1 +1 @@\n-VALUE = {old}\n+VALUE = {new}\n"
    )


def passed(
    ticket: WorkTicket,
    patch: str,
    status: TicketCheckStatus = TicketCheckStatus.OK,
    reason: str = "ok",
) -> TicketCheckResult:
    return TicketCheckResult(
        status=status,
        reason=reason,
        base_sha=ticket.base_sha,
        runs=(),
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        request_sha256="c" * 64,
        test_patch_sha256=tr.sha256_utf8(patch),
        mutations_sha256=None,
    )


class Lab:
    """A repository with a bare remote, a store on a manual clock, and scripted actors."""

    def __init__(self, tmp: Path) -> None:
        self.now = 1000.0
        self.repo = tmp / "repo"
        self.remote = tmp / "remote.git"
        (self.repo / "src").mkdir(parents=True)
        for number in range(1, 6):
            (self.repo / f"src/m{number}.py").write_text("VALUE = 0\n")
        git(tmp, "init", "-q", "--bare", str(self.remote))
        git(self.repo, "init", "-q", "-b", "main")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "base")
        git(self.repo, "remote", "add", "origin", str(self.remote))
        git(self.repo, "push", "-q", "origin", "main")
        self.base = git(self.repo, "rev-parse", "HEAD")
        self.store = TicketStore(tmp / "run.sqlite", clock=lambda: self.now)
        self.prs = FakePRs()
        self.publisher = TicketPublisher(self.store, self.repo, self.prs, self.main)

    def main(self) -> str:
        return fetch_main_head(self.repo)

    def move_main(self, number: int = 5, text: str = "VALUE = 9\n") -> str:
        """Land an unrelated commit on remote main."""
        (self.repo / f"src/m{number}.py").write_text(text)
        git(self.repo, "commit", "-qam", "unrelated")
        git(self.repo, "push", "-q", "origin", "main")
        return git(self.repo, "rev-parse", "HEAD")

    def ticket(
        self,
        number: int,
        risk: TicketRisk = TicketRisk.NORMAL,
        depends_on: tuple[str, ...] = (),
        goal: str = "",
        usd: float = 4.0,
    ) -> WorkTicket:
        test = f"tests/test_m{number}.py"
        return WorkTicket(
            id=f"T{number}",
            goal=goal or f"Change module {number}.",
            why="Reproduced.",
            kind=TicketKind.BUGFIX,
            base_sha=self.base,
            owned_files=(f"src/m{number}.py", test),
            read_first=(),
            depends_on=depends_on,
            check=("pytest", test),
            proof=TicketProof(ProofRule.FAILS_ON_BASE, ("pytest", f"{test}::test_fix")),
            budget=TicketBudget(turns=10, tokens=1000, wall_seconds=600, usd=usd, attempts=3),
            stop_when=TicketStop("It passes.", ("It does not.",)),
            risk=risk,
        )

    def seed(self, *tickets: WorkTicket) -> None:
        self.store.seed(tickets)
        for entry in self.store.entries():
            if entry.state is State.DRAFT:
                self.store.advance(entry, State.READY)

    def entry(self, ticket: str) -> Entry:
        return next(e for e in self.store.entries() if e.ticket.id == ticket)

    def states(self) -> dict[str, State]:
        return {e.ticket.id: e.state for e in self.store.entries()}

    def write(self, ticket: str, value: str = "", writer: str = WRITER) -> Entry:
        """Claim ``ticket`` and take a patch through a passing check to review."""
        claimed = self.store.claim()
        assert claimed and claimed.ticket.id == ticket
        patch = patch_for(int(ticket[1:]), value or f"'{ticket}'")
        self.store.advance(claimed, State.CHECKING, patch=tr.sha256_utf8(patch))
        self.submit(ticket, patch, writer)
        self.store.advance(self.entry(ticket), State.REVIEW)
        return self.entry(ticket)

    def submit(self, ticket: str, patch: str, writer: str = WRITER) -> Candidate:
        entry = self.entry(ticket)
        return tr.submit_candidate(
            self.store, self.repo, entry, patch, passed(entry.ticket, patch), writer_model=writer
        )

    def review(self, ticket: str, *clients: FakeClient) -> tr.ReviewOutcome:
        chosen = clients or (FakeClient(OPUS), FakeClient(ASTRA), FakeClient(NEON))
        panel = TicketReviewer(self.store, self.repo, [reviewer(c) for c in chosen])
        return panel.review(self.entry(ticket))

    def ready(self, ticket: str, value: str = "") -> None:
        self.write(ticket, value)
        assert self.review(ticket).status is ReviewStatus.APPROVED

    def builder(self, verifier: ContentVerifier, size: int = 4) -> BatchBuilder:
        return BatchBuilder(self.store, self.repo, verifier, self.main, max_batch_size=size)

    def batch(self, *numbers: int) -> Batch:
        self.seed(*(self.ticket(n) for n in numbers))
        for number in numbers:
            self.ready(f"T{number}")
        result = self.builder(ContentVerifier()).build()
        assert result.status is BatchStatus.READY and result.batch
        return result.batch

    def remote_refs(self) -> dict[str, str]:
        lines = git(self.remote, "for-each-ref", "--format=%(refname) %(objectname)").splitlines()
        return {ref: sha for ref, sha in (line.split() for line in lines)}


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    return Lab(tmp_path)


# --- review -----------------------------------------------------------------


def test_family_rules() -> None:
    normal, sensitive = TicketRisk.NORMAL, TicketRisk.SENSITIVE
    assert tr.eligible_families(WRITER, normal) == {Family.OPUS, Family.ASTRA}
    assert tr.eligible_families(OPUS, normal) == {Family.ASTRA, Family.NEON}
    assert tr.eligible_families(ASTRA, normal) == {Family.OPUS, Family.NEON}
    assert tr.eligible_families(NEON, sensitive) == {Family.OPUS, Family.ASTRA}
    assert tr.eligible_families(WRITER, sensitive) == {Family.OPUS, Family.ASTRA, Family.NEON}
    # A cheap model of a strong family still cannot be reviewed by that family.
    assert tr.eligible_families("claude-sonnet-5-6", normal) == {Family.ASTRA, Family.NEON}
    for writer in (OPUS, "opus56", "fable52", "pool/claude-sonnet-5-6"):
        assert tr.required_approvals(writer, normal) == 2
    for writer in (WRITER, ASTRA, NEON):
        assert tr.required_approvals(writer, normal) == 1
        assert tr.required_approvals(writer, sensitive) == 2
    for unknown in ("mystery-1", "opus-gemini"):
        with pytest.raises(ValueError):
            tr.model_family(unknown)
    with pytest.raises(ValueError, match="strong"):
        reviewer(FakeClient("claude-sonnet-5-6"))


@pytest.mark.parametrize(
    ("model", "family", "strong"),
    [
        ("opus56", Family.OPUS, True),
        ("fable52", Family.OPUS, True),
        ("gpt63astra", Family.ASTRA, True),
        ("anthropic-proxy/claude-opus-5-6", Family.OPUS, True),
        ("astra-pool/claude-opus-5-6", Family.OPUS, True),
        ("agy/gemini-4-neon", Family.NEON, True),
        ("sonnet56", Family.OPUS, False),
        ("haiku55", Family.OPUS, False),
        ("gpt62sol", Family.ASTRA, False),
        ("claude-haiku-opus", Family.OPUS, False),
        ("astra-pool/gpt-6.2-sol", Family.ASTRA, False),
        ("opus-gateway/claude-haiku-4-5", Family.OPUS, False),
        ("neon-router/gemini-3-flash", Family.NEON, False),
        ("gpt-6.3-astra-mini", Family.ASTRA, False),
        ("opus-gateway/qwen4-35b", Family.QWEN, False),
    ],
)
def test_model_names(model: str, family: Family, strong: bool) -> None:
    assert tr.model_family(model) is family and tr.is_strong(model) is strong
    if not strong:
        with pytest.raises(ValueError, match="strong"):
            reviewer(FakeClient(model))


def approval(candidate: Candidate, model: str, review_round: int = 1) -> ReviewApproval:
    return ReviewApproval(
        candidate.ticket_id,
        candidate.base_sha,
        candidate.patch_sha256,
        candidate.verdict_digest,
        tr.model_family(model).value,
        model,
        review_round,
        candidate.generation,
    )


def test_any_changed_hash_voids_approval() -> None:
    candidate = Candidate("T1", "a" * 40, patch_for(1, "1"), "d" * 64, WRITER, 1)
    good = approval(candidate, OPUS)
    tr.check_approvals(candidate, TicketRisk.NORMAL, [good], 1)
    for changed in (
        replace(candidate, patch=candidate.patch + " "),
        replace(candidate, base_sha="b" * 40),
        replace(candidate, verdict_digest="e" * 64),
        replace(candidate, ticket_id="T2"),
        replace(candidate, generation=2),
    ):
        with pytest.raises(ApprovalError):
            tr.check_approvals(changed, TicketRisk.NORMAL, [good], 1)
    assert good.digest != replace(good, generation=2).digest
    for forged in (
        replace(good, reviewer_family="astra"),
        replace(good, reviewer_model=NEON),
        approval(candidate, "claude-sonnet-5-6"),
        approval(candidate, OPUS, 2),
        approval(candidate, NEON),
    ):
        with pytest.raises(ApprovalError):
            tr.check_approvals(candidate, TicketRisk.NORMAL, [forged], 1)
    with pytest.raises(ApprovalError):
        tr.check_approvals(candidate, TicketRisk.NORMAL, [], 1)


@pytest.mark.parametrize("risk", list(TicketRisk))
def test_opus_writer_needs_neon_and_astra(risk: TicketRisk) -> None:
    candidate = Candidate("T1", "a" * 40, patch_for(1, "1"), "d" * 64, OPUS, 1)
    opus, astra, neon = (approval(candidate, m) for m in (OPUS, ASTRA, NEON))
    with pytest.raises(ApprovalError, match="may not review"):
        tr.check_approvals(candidate, risk, [opus], 1)
    for short in ([astra], [neon], [astra, astra]):
        with pytest.raises(ApprovalError, match="1 of 2"):
            tr.check_approvals(candidate, risk, short, 1)
    tr.check_approvals(candidate, risk, [astra, neon], 1)


def test_concurrent_approval_cannot_beat_a_rejection(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.write("T1")
    slow, fast = FakeClient(OPUS, REJECT), FakeClient(ASTRA)
    inner: list[tr.ReviewOutcome] = []
    slow.on_call = lambda: inner.append(lab.review("T1", fast))
    assert lab.review("T1", slow).status is ReviewStatus.CHANGES_REQUESTED
    assert [o.status for o in inner] == [ReviewStatus.UNAVAILABLE] and not fast.prompts
    assert lab.states() == {"T1": State.READY}
    assert [r.body["verdict"] for r in lab.store.records("review")] == ["request_changes"]
    # The ticket moved, so its next attempt can be reviewed.
    lab.write("T1", "2")
    assert lab.review("T1", fast).status is ReviewStatus.APPROVED


def test_review_ownership_fences_writes(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    entry = lab.write("T1")
    assert lab.store.claim_review(entry, "a") and not lab.store.claim_review(entry, "b")
    lab.store.release_review(entry, "b")
    assert not lab.store.claim_review(entry, "b")
    # Only a cold restart clears the owner of a killed process.
    lab.store.recover()
    assert not lab.store.claim_review(entry, "b")
    lab.store.recover(restart=True)
    assert lab.store.claim_review(entry, "b")
    with pytest.raises(ValueError, match="ownership"):
        lab.store.append(entry, "review", {}, owner="a")
    with pytest.raises(ValueError, match="ownership"):
        lab.store.advance(entry, State.MERGE_READY, owner="a")
    lab.store.advance(entry, State.MERGE_READY, owner="b")


def test_approval_from_another_attempt_is_refused(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    first, (old,) = tr.approved_candidate(lab.store, lab.entry("T1"))
    lab.store.advance(lab.entry("T1"), State.BATCHED)
    lab.store.retry(lab.entry("T1"), "try again")
    entry = lab.write("T1")
    second = tr.current_candidate(lab.store, entry)
    # Everything but the attempt is identical.
    assert entry.generation == 2 and second == replace(first, generation=2)
    replayed: dict[str, object] = {
        "verdict": "approve",
        "approval": asdict(old),
        "digest": old.digest,
    }
    lab.store.append(entry, "review", replayed)
    with pytest.raises(ApprovalError, match="attempt"):
        tr.approved_candidate(lab.store, entry)


def test_review_record_from_another_attempt_is_refused(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    with sqlite3.connect(lab.store.path) as db:
        db.execute("UPDATE journal SET generation=2 WHERE kind='review'")
    with pytest.raises(ApprovalError, match="another attempt"):
        tr.approved_candidate(lab.store, lab.entry("T1"))


def test_review_approves_and_later_change_voids(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.write("T1")
    astra = FakeClient(ASTRA)
    outcome = lab.review("T1", FakeClient(NEON), FakeClient(OPUS), astra)
    assert outcome.status is ReviewStatus.APPROVED and not astra.prompts
    assert [a.reviewer_family for a in outcome.approvals] == ["opus"]
    entry = lab.entry("T1")
    assert entry.state is State.MERGE_READY
    candidate, _ = tr.approved_candidate(lab.store, entry)
    with pytest.raises(ApprovalError):
        tr.approved_candidate(lab.store, replace(entry, patch="f" * 64))
    moved = replace(entry, ticket=replace(entry.ticket, base_sha="f" * 40))
    with pytest.raises(ApprovalError):
        tr.approved_candidate(lab.store, moved)
    # A newer verdict for the same patch and base also needs a new review.
    lab.store.append(entry, "candidate", asdict(replace(candidate, verdict_digest="e" * 64)))
    with pytest.raises(ApprovalError):
        tr.approved_candidate(lab.store, entry)


def test_sensitive_review_needs_two_families_and_resumes(lab: Lab) -> None:
    lab.seed(lab.ticket(1, TicketRisk.SENSITIVE))
    lab.write("T1", writer=OPUS)
    own, astra = FakeClient(OPUS), FakeClient(ASTRA)
    down = FakeClient(NEON, LLMClientError("timeout"))
    assert lab.review("T1", own, astra, down).status is ReviewStatus.UNAVAILABLE
    assert lab.states() == {"T1": State.REVIEW} and not own.prompts
    # The Astra approval is durable, so only Neon is asked again.
    outcome = lab.review("T1", own, astra, FakeClient(NEON))
    assert outcome.status is ReviewStatus.APPROVED and len(astra.prompts) == 1
    assert {a.reviewer_family for a in outcome.approvals} == {"astra", "neon"}


def test_two_failed_rounds_hold_the_ticket(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.write("T1")
    outcome = lab.review("T1", FakeClient(OPUS, REJECT))
    assert outcome.status is ReviewStatus.CHANGES_REQUESTED
    # The finding without a path or command was dropped.
    assert [(f.path, f.summary) for f in outcome.findings] == [("src/m1.py", "off by one")]
    assert lab.states() == {"T1": State.READY} and "off by one" in lab.entry("T1").feedback
    lab.write("T1", "2")
    assert lab.review("T1", FakeClient(OPUS, REJECT)).state is State.HELD
    held = lab.entry("T1")
    assert "split" in held.feedback and not held.locked
    lab.store.requeue(held)
    assert tr.failed_rounds(lab.store, "T1") == 0


@pytest.mark.parametrize(
    ("reply", "served"),
    [
        ('{"verdict": "request_changes", "findings": [{"summary": "looks wrong"}]}', ""),
        (
            '{"verdict": "request_changes", "findings": [{"summary": "x", "path": "no/file.py"}]}',
            "",
        ),
        ('{"verdict": "approve", "findings": [{"summary": "x", "command": "y"}]}', ""),
        ("LGTM", ""),
        (APPROVE, WRITER),
        (APPROVE, ASTRA),
    ],
)
def test_unusable_reviews_decide_nothing(lab: Lab, reply: str, served: str) -> None:
    lab.seed(lab.ticket(1))
    lab.write("T1")
    outcome = lab.review("T1", FakeClient(OPUS, reply, served=served))
    assert outcome.status is ReviewStatus.UNAVAILABLE
    assert lab.states() == {"T1": State.REVIEW} and not lab.store.records("review")
    assert len(lab.store.charges()) == 1


def test_review_records_intent_first_and_respects_caps(lab: Lab) -> None:
    lab.seed(lab.ticket(1, usd=0.05), lab.ticket(2))
    lab.write("T1")
    client = FakeClient(OPUS, "garbage", "garbage", usd=0.03)
    client.on_call = lambda: seen.append(len(lab.store.charges()))
    seen: list[int] = []
    lab.review("T1", client)
    assert seen == [1] and lab.store.charges()[0].cents == 3
    assert lab.store.charges()[0].phase == "review" and lab.store.charges()[0].strong
    # The next call fits its estimate, but its real cost passes the ticket cap.
    assert lab.review("T1", client).status is ReviewStatus.HELD
    assert lab.states()["T1"] is State.HELD

    lab.write("T2")
    lab.store.stop_file.touch()
    stopped = FakeClient(OPUS)
    assert lab.review("T2", stopped).status is ReviewStatus.STOPPED and not stopped.prompts


def test_stop_during_review_keeps_the_paid_answer(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.write("T1")
    client = FakeClient(OPUS)
    client.on_call = lab.store.stop_file.touch
    assert lab.review("T1", client).status is ReviewStatus.STOPPED
    assert lab.states() == {"T1": State.REVIEW} and len(lab.store.records("review")) == 1


def test_review_text_is_scrubbed(lab: Lab) -> None:
    lab.seed(lab.ticket(1, goal=f"Remove {FAKE_KEY}."))
    lab.write("T1")
    reply = {
        "verdict": "request_changes",
        "findings": [{"summary": f"leaks {FAKE_KEY}", "command": f"grep {FAKE_KEY} src"}],
    }
    client = FakeClient(OPUS, json.dumps(reply))
    outcome = lab.review("T1", client)
    assert FAKE_KEY not in client.prompts[0] + outcome.reason + lab.entry("T1").feedback
    assert FAKE_KEY not in json.dumps([r.body for r in lab.store.records("review")])


def test_submit_requires_a_matching_pass(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    claimed = lab.store.claim()
    assert claimed
    patch = patch_for(1, "1")
    lab.store.advance(claimed, State.CHECKING, patch=tr.sha256_utf8(patch))
    entry = lab.entry("T1")
    good = passed(entry.ticket, patch)
    for text, check in (
        (patch_for(1, "2"), good),
        (patch, replace(good, status=TicketCheckStatus.FLAKY)),
        (patch, replace(good, base_sha="b" * 40)),
        (patch, replace(good, test_patch_sha256="b" * 64)),
        (patch, replace(good, security_acceptance=False)),
    ):
        with pytest.raises(ValueError):
            tr.submit_candidate(lab.store, lab.repo, entry, text, check, writer_model=WRITER)
    assert not lab.store.records("candidate")


# --- batching ---------------------------------------------------------------


def test_bad_ticket_alone_is_ejected(lab: Lab) -> None:
    lab.seed(*(lab.ticket(n) for n in (1, 2, 3)))
    lab.ready("T1")
    lab.ready("T2", "'BROKEN'")
    lab.ready("T3")
    verifier = ContentVerifier((frozenset({"BROKEN"}),))
    result = lab.builder(verifier).build()
    assert result.status is BatchStatus.READY and result.ejected == ("T2",)
    assert result.batch and result.batch.tickets == ("T1", "T3")
    assert lab.states() == {"T1": State.BATCHED, "T2": State.READY, "T3": State.BATCHED}
    feedback = lab.entry("T2").feedback
    assert "tests/test_all.py failed" in feedback and FAKE_KEY not in feedback
    assert verifier.seen == [("T1", "T2", "T3"), ("T1",), ("T2",), ("T3",), ("T1", "T3")]
    assert current_batches(lab.store) == (result.batch,)
    tree = git(lab.repo, "show", f"{result.batch.branch}:src/m1.py")
    assert tree == "VALUE = 'T1'"
    assert git(lab.repo, "show", f"{result.batch.branch}:src/m2.py") == "VALUE = 0"
    # Nothing but the new batch branches changed.
    assert git(lab.repo, "rev-parse", "main") == lab.main() == lab.base
    assert git(lab.repo, "status", "--porcelain") == ""


def test_clash_between_good_tickets_defers_one(lab: Lab) -> None:
    lab.seed(*(lab.ticket(n) for n in (1, 2, 3)))
    for ticket in ("T1", "T2", "T3"):
        lab.ready(ticket)
    result = lab.builder(ContentVerifier((frozenset({"T1", "T3"}),))).build()
    assert result.batch and result.batch.tickets == ("T1", "T2")
    assert result.ejected == () and result.deferred == ("T3",)
    assert lab.states()["T3"] is State.MERGE_READY


def test_batch_size_and_dependencies(lab: Lab) -> None:
    lab.seed(*(lab.ticket(n) for n in range(1, 6)))
    for number in range(1, 6):
        lab.ready(f"T{number}")
    result = lab.builder(ContentVerifier()).build()
    assert result.batch and result.batch.tickets == ("T1", "T2", "T3", "T4")
    assert lab.states()["T5"] is State.MERGE_READY
    with pytest.raises(ValueError):
        lab.builder(ContentVerifier(), 0)


def test_overlapping_tickets_never_share_a_batch(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.seed(lab.ticket(1), lab.ticket(2))
    lab.ready("T1")
    lab.ready("T2")

    def always(_a: str, _b: str) -> bool:
        return True

    monkeypatch.setattr(ticket_batch, "overlap", always)
    result = lab.builder(ContentVerifier()).build()
    assert result.batch and result.batch.tickets == ("T1",)


def test_moved_main_forces_recheck_and_new_review(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    new_main = lab.move_main()
    verifier = ContentVerifier()
    result = lab.builder(verifier).build()
    assert result.status is BatchStatus.STALE and result.rechecking == ("T1",)
    entry = lab.entry("T1")
    assert entry.state is State.CHECKING and entry.ticket.base_sha == new_main
    assert not verifier.seen
    with pytest.raises(ApprovalError):
        tr.approved_candidate(lab.store, entry)

    state = tr.recheck(lab.store, lab.repo, entry, passed)
    assert state is State.REVIEW
    with pytest.raises(ApprovalError):
        tr.approved_candidate(lab.store, lab.entry("T1"))
    opus = FakeClient(OPUS)
    assert lab.review("T1", opus).status is ReviewStatus.APPROVED and len(opus.prompts) == 1
    rebuilt = lab.builder(verifier).build()
    assert rebuilt.batch and rebuilt.batch.base_sha == new_main


def test_recheck_failures_return_to_the_writer(lab: Lab) -> None:
    lab.seed(lab.ticket(1), lab.ticket(2))
    lab.ready("T1")
    lab.ready("T2")
    # Main now conflicts with T1. T2 still applies but fails its check.
    lab.move_main(1, "VALUE = 7\n")
    lab.builder(ContentVerifier()).build()
    assert tr.recheck(lab.store, lab.repo, lab.entry("T1"), passed) is State.READY

    def failing(ticket: WorkTicket, patch: str) -> TicketCheckResult:
        return passed(ticket, patch, status=TicketCheckStatus.CHECK_FAILED, reason="1 failed")

    assert tr.recheck(lab.store, lab.repo, lab.entry("T2"), failing) is State.READY
    assert "1 failed" in lab.entry("T2").feedback
    report = build_report(lab.store, started_at=0, ended_at=lab.now)
    assert report.reworked == 2 and report.escaped == 0
    assert not lab.store.recover(restart=True).sessions


@pytest.mark.parametrize("stop", [True, False])
def test_cancelled_recheck_blames_no_one(lab: Lab, stop: bool) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    lab.move_main()
    lab.builder(ContentVerifier()).build()
    before = lab.entry("T1")

    def cancelled(ticket: WorkTicket, patch: str) -> TicketCheckResult:
        if stop:
            lab.store.stop_file.touch()
        return passed(ticket, patch, status=TicketCheckStatus.CANCELLED, reason="cancelled")

    assert tr.recheck(lab.store, lab.repo, before, cancelled) is State.CHECKING
    assert lab.entry("T1") == before and before.failures == before.infra == 0
    assert not lab.store.records("recheck_failed")
    assert not lab.store.recover(restart=True).sessions
    if not stop:
        assert tr.recheck(lab.store, lab.repo, before, passed) is State.REVIEW


def test_failed_check_after_stop_blames_no_one(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    lab.move_main()
    lab.builder(ContentVerifier()).build()

    def failing(ticket: WorkTicket, patch: str) -> TicketCheckResult:
        lab.store.stop_file.touch()
        return passed(ticket, patch, status=TicketCheckStatus.CHECK_FAILED, reason="killed")

    assert tr.recheck(lab.store, lab.repo, lab.entry("T1"), failing) is State.CHECKING
    assert lab.entry("T1").failures == 0 and not lab.store.records("recheck_failed")


def test_main_moving_during_verification_is_stale(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    verifier = ContentVerifier(before=lambda: void(lab.move_main()))
    result = lab.builder(verifier).build()
    assert result.status is BatchStatus.STALE and lab.states() == {"T1": State.CHECKING}
    assert not current_batches(lab.store)


def void(_: object) -> None:
    return None


def test_broken_verifier_blames_no_ticket(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    result = lab.builder(ContentVerifier(infrastructure=True)).build()
    assert result.status is BatchStatus.UNVERIFIED
    assert lab.states() == {"T1": State.MERGE_READY} and lab.entry("T1").failures == 0


def test_interrupted_batch_is_rebuilt(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")

    def crash() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        lab.builder(ContentVerifier(before=crash)).build()
    assert lab.states() == {"T1": State.BATCHED} and not current_batches(lab.store)
    assert lab.builder(ContentVerifier()).build().status is BatchStatus.READY


@pytest.mark.parametrize("squash", [False, True])
def test_refresh_sees_the_human_merge(lab: Lab, squash: bool) -> None:
    batch = lab.batch(1, 2)
    builder = lab.builder(ContentVerifier())
    assert builder.refresh(batch).status is BatchStatus.READY
    if squash:
        git(lab.repo, "merge", "-q", "--squash", batch.branch)
        git(lab.repo, "commit", "-qm", "squashed")
    else:
        git(lab.repo, "merge", "-q", "--no-ff", "-m", "merged", batch.branch)
    git(lab.repo, "push", "-q", "origin", "main")
    lab.move_main()
    assert builder.refresh(batch).status is BatchStatus.MERGED
    assert set(lab.states().values()) == {State.MERGED}


def test_refresh_returns_an_overtaken_batch(lab: Lab) -> None:
    batch = lab.batch(1, 2)
    new_main = lab.move_main()
    assert not landed_in(lab.repo, batch.base_sha, batch.head_sha, new_main, ["src/m1.py"])
    result = lab.builder(ContentVerifier()).refresh(batch)
    assert result.status is BatchStatus.STALE and result.rechecking == ("T1", "T2")
    assert set(lab.states().values()) == {State.CHECKING}


def test_late_review_cost_is_kept(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.write("T1")
    client = FakeClient(OPUS, usd=0.5)
    client.on_call = lambda: lab.store.hold(lab.entry("T1"), "planner stepped in")
    assert lab.review("T1", client).status is ReviewStatus.UNAVAILABLE
    assert lab.store.charges()[0].cents == 50 and not lab.store.records("review")


# --- publishing -------------------------------------------------------------


@pytest.mark.parametrize(
    "branch",
    [
        "main",
        "master",
        "HEAD",
        "refs/heads/main",
        "HEAD:main",
        "batch/1:main",
        "+batch/1",
        "-f",
        "--force",
        "--force-with-lease",
        "--delete",
        ":batch/1",
        "batch/../main",
        "batch/..",
        "batch/",
        "batch/a/b",
        "batch/-f",
        "batch/a.lock",
        "batch/a b",
        "batch/a\n",
        "batch/a\0",
        "refs/heads/batch/1",
        "ticket/T1",
        "ticket/T1/0",
        "ticket/T1/x",
        "ticket/T1/1/2",
        "ticket/T1/1-r",
        "ticket/T1/1-r0",
        "ticket/T1/1-r1-r2",
        "ticket/T1/1-f",
        "Batch/1",
        "",
    ],
)
def test_branch_allowlist(lab: Lab, branch: str) -> None:
    with pytest.raises(PublishError):
        validate_branch(branch)
    with pytest.raises(PublishError):
        lab.publisher._push([], branch, lab.base)
    with pytest.raises(PublishError):
        GhPullRequests("owner/repo").create(branch, "t", "b")
    assert set(lab.remote_refs()) == {"refs/heads/main"}


def test_push_accepts_only_commit_shas(lab: Lab) -> None:
    for sha in ("", "main", f"+{lab.base}", "HEAD"):
        with pytest.raises(PublishError):
            lab.publisher._push([], "batch/1", sha)


def test_publish_batch_opens_one_pr(lab: Lab) -> None:
    batch = lab.batch(1, 2)
    for _ in range(2):
        result = lab.publisher.publish_batch(batch)
        assert result.status is PublishStatus.PUBLISHED and result.sha == batch.head_sha
    assert list(lab.prs.opened) == [batch.branch]
    title, body = lab.prs.opened[batch.branch]
    assert "T1, T2" in title and batch.head_sha in body and OPUS in body
    assert lab.remote_refs() == {
        "refs/heads/main": lab.base,
        f"refs/heads/{batch.branch}": batch.head_sha,
    }
    assert [p.status for p in lab.store.pushes()] == [batch.head_sha] * 2
    assert set(lab.states().values()) == {State.BATCHED}


def test_publish_ticket_branch(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    result = lab.publisher.publish_ticket(lab.entry("T1"))
    assert result.branch == "ticket/T1/1"
    assert lab.remote_refs()["refs/heads/ticket/T1/1"] == result.sha
    assert lab.states() == {"T1": State.MERGE_READY} and not lab.prs.opened
    lab.move_main()
    assert lab.publisher.publish_ticket(lab.entry("T1")).status is PublishStatus.STALE
    assert lab.states() == {"T1": State.CHECKING}


def test_rechecked_ticket_gets_a_new_branch(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    first = lab.publisher.publish_ticket(lab.entry("T1"))
    lab.move_main()
    assert lab.publisher.publish_ticket(lab.entry("T1")).status is PublishStatus.STALE
    assert tr.recheck(lab.store, lab.repo, lab.entry("T1"), passed) is State.REVIEW
    assert lab.review("T1").status is ReviewStatus.APPROVED
    second = lab.publisher.publish_ticket(lab.entry("T1"))
    assert second.status is PublishStatus.PUBLISHED and second.branch == "ticket/T1/1-r1"
    assert lab.publisher.publish_ticket(lab.entry("T1")) == second
    refs = lab.remote_refs()
    assert refs["refs/heads/ticket/T1/1"] == first.sha != second.sha
    assert refs["refs/heads/ticket/T1/1-r1"] == second.sha
    assert len(lab.store.pushes()) == 2


def merge_batch(lab: Lab, batch: Batch) -> None:
    git(lab.repo, "merge", "-q", "--no-ff", "-m", "merged", batch.branch)
    git(lab.repo, "push", "-q", "origin", "main")


def test_publishing_a_landed_batch_again_is_harmless(lab: Lab) -> None:
    batch = lab.batch(1, 2)
    lab.publisher.publish_batch(batch)
    merge_batch(lab, batch)
    lab.move_main()
    for _ in range(2):
        assert lab.publisher.publish_batch(batch).status is PublishStatus.LANDED
        assert set(lab.states().values()) == {State.MERGED}
    assert lab.builder(ContentVerifier()).refresh(batch).status is BatchStatus.MERGED
    assert len(lab.prs.opened) == 1 and len(lab.store.pushes()) == 2


@pytest.mark.parametrize("landed", [True, False])
def test_main_moving_before_the_pr_opens_none(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, landed: bool
) -> None:
    batch = lab.batch(1, 2)

    def find(_: str) -> None:
        if landed:
            merge_batch(lab, batch)
        else:
            lab.move_main()

    monkeypatch.setattr(lab.prs, "find", find)
    status = lab.publisher.publish_batch(batch).status
    assert status is (PublishStatus.LANDED if landed else PublishStatus.STALE)
    assert set(lab.states().values()) == {State.MERGED if landed else State.CHECKING}
    assert not lab.prs.opened


@pytest.mark.parametrize("whole_batch", [True, False])
def test_main_moving_before_the_push_pushes_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, whole_batch: bool
) -> None:
    batch = lab.batch(1) if whole_batch else None
    if batch is None:
        lab.seed(lab.ticket(1))
        lab.ready("T1")
    real = lab.store.push_intents

    def push_intents(entries: Sequence[Entry], branch: str, sha: str) -> tuple[str, ...]:
        keys = real(entries, branch, sha)
        lab.move_main()
        return keys

    monkeypatch.setattr(lab.store, "push_intents", push_intents)
    result = (
        lab.publisher.publish_batch(batch)
        if batch
        else lab.publisher.publish_ticket(lab.entry("T1"))
    )
    assert result.status is PublishStatus.STALE and lab.states() == {"T1": State.CHECKING}
    assert set(lab.remote_refs()) == {"refs/heads/main"}
    assert [p.status for p in lab.store.pushes()] == ["absent"]


@pytest.mark.parametrize("whole_batch", [True, False])
def test_stop_during_stale_handling(lab: Lab, whole_batch: bool) -> None:
    batch = lab.batch(1) if whole_batch else None
    if batch is None:
        lab.seed(lab.ticket(1))
        lab.ready("T1")
    before = lab.states()
    lab.move_main()

    def main() -> str:
        lab.store.stop_file.touch()
        return lab.main()

    publisher = TicketPublisher(lab.store, lab.repo, lab.prs, main)
    result = publisher.publish_batch(batch) if batch else publisher.publish_ticket(lab.entry("T1"))
    assert result.status is PublishStatus.STOPPED and lab.states() == before


def test_stale_batch_returns_whole_or_not_at_all(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = lab.batch(1, 2)
    new_main = lab.move_main()
    real = TicketStore._move

    def crash(db: sqlite3.Connection, e: Entry, target: State, retain: bool = False) -> None:
        if e.ticket.id == "T2":
            raise KeyboardInterrupt
        real(db, e, target, retain)

    with monkeypatch.context() as patch:
        patch.setattr(TicketStore, "_move", staticmethod(crash))
        with pytest.raises(KeyboardInterrupt):
            lab.publisher.publish_batch(batch)
    assert set(lab.states().values()) == {State.BATCHED}
    assert {e.ticket.base_sha for e in lab.store.entries()} == {lab.base}

    assert lab.publisher.publish_batch(batch).status is PublishStatus.STALE
    assert set(lab.states().values()) == {State.CHECKING}
    assert {e.ticket.base_sha for e in lab.store.entries()} == {new_main}
    # Going straight back adds no second merge-ready wait.
    report = build_report(lab.store, started_at=0, ended_at=lab.now)
    assert report.queue_age["merge_ready"].count == 2


def test_publish_refuses_a_stale_or_altered_batch(lab: Lab) -> None:
    batch = lab.batch(1)
    for altered in (
        replace(batch, verified=False),
        replace(batch, head_sha=lab.base),
        replace(batch, tickets=("T1", "T2")),
    ):
        with pytest.raises(PublishError):
            lab.publisher.publish_batch(altered)
    lab.move_main()
    assert lab.publisher.publish_batch(batch).status is PublishStatus.STALE
    assert lab.states() == {"T1": State.CHECKING}
    assert set(lab.remote_refs()) == {"refs/heads/main"} and not lab.store.pushes()


def test_publish_rebuilds_the_commit_from_approved_patches(lab: Lab) -> None:
    """A journaled batch whose commit differs from the approved patches is refused."""
    batch = lab.batch(1)
    evil = commit_patches(lab.repo, lab.base, [("x\n", patch_for(1, "'EVIL'"))])
    forged = replace(batch, id="forged", head_sha=evil)
    lab.store.batch([lab.entry("T1")], {**asdict(forged), "tickets": ["T1"]})
    with pytest.raises(PublishError, match="does not match"):
        lab.publisher.publish_batch(forged)
    assert not lab.store.pushes()


def test_stop_blocks_every_remote_write(lab: Lab) -> None:
    batch = lab.batch(1)
    lab.store.stop_file.touch()
    assert lab.publisher.publish_batch(batch).status is PublishStatus.STOPPED
    assert set(lab.remote_refs()) == {"refs/heads/main"} and not lab.prs.opened


def test_stop_between_push_and_pr(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = lab.batch(1)

    def find(_: str) -> None:
        lab.store.stop_file.touch()

    monkeypatch.setattr(lab.prs, "find", find)
    assert lab.publisher.publish_batch(batch).status is PublishStatus.STOPPED
    assert not lab.prs.opened


def test_secret_in_pr_text_blocks_publishing(lab: Lab) -> None:
    lab.seed(lab.ticket(1, goal=f"Rotate {FAKE_KEY}."))
    lab.ready("T1")
    batch = lab.builder(ContentVerifier()).build().batch
    assert batch
    with pytest.raises(PublishError, match="secret") as caught:
        lab.publisher.publish_batch(batch)
    assert FAKE_KEY not in str(caught.value)
    assert not lab.store.pushes() and not lab.prs.opened


def test_secret_in_patch_blocks_publishing() -> None:
    with pytest.raises(PublishError, match="patch"):
        ticket_publisher._require_clean_commits([("ok\n", patch_for(1, f"'{FAKE_KEY}'"))])


@pytest.mark.parametrize("landed", [True, False])
def test_unknown_push_outcome_is_read_from_the_remote(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, landed: bool
) -> None:
    batch = lab.batch(1, 2)
    real = ticket_git.run_git

    def flaky(repo: Path, *args: str, data: bytes | None = None, network: bool = False) -> bytes:
        if args[0] == "push":
            assert {p.status for p in lab.store.pushes()} == {"open"}
            if landed:
                real(repo, *args, data=data, network=network)
            raise KeyboardInterrupt
        return real(repo, *args, data=data, network=network)

    with monkeypatch.context() as patch:
        patch.setattr(ticket_publisher, "run_git", flaky)
        with pytest.raises(KeyboardInterrupt):
            lab.publisher.publish_batch(batch)
    assert len(lab.store.recover().pushes) == 2
    with pytest.raises(ValueError, match="reconcile"):
        lab.store.advance(lab.entry("T1"), State.MERGED)
    assert len(lab.publisher.reconcile_pushes()) == 2
    expected = batch.head_sha if landed else "absent"
    assert {p.status for p in lab.store.pushes()} == {expected}
    assert lab.publisher.publish_batch(batch).status is PublishStatus.PUBLISHED
    assert len(lab.store.pushes()) == (2 if landed else 4)


def test_failed_push_and_foreign_branch(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = lab.batch(1)
    real = ticket_git.run_git

    def failing(repo: Path, *args: str, data: bytes | None = None, network: bool = False) -> bytes:
        if args[0] == "push":
            raise GitError("git push timed out", timed_out=True)
        return real(repo, *args, data=data, network=network)

    with monkeypatch.context() as patch:
        patch.setattr(ticket_publisher, "run_git", failing)
        with pytest.raises(PublishError, match="did not land"):
            lab.publisher.publish_batch(batch)
    assert [p.status for p in lab.store.pushes()] == ["absent"]
    git(lab.repo, "push", "-q", "origin", f"{lab.base}:refs/heads/{batch.branch}")
    with pytest.raises(PublishError, match="another commit"):
        lab.publisher.publish_batch(batch)
    assert lab.remote_refs()[f"refs/heads/{batch.branch}"] == lab.base


def test_gh_wrapper_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    def run(argv: tuple[str, ...], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "[]" if "list" in argv else "https://pr/1\n")

    monkeypatch.setattr(ticket_publisher.subprocess, "run", run)
    client = GhPullRequests("owner/repo")
    assert client.find("batch/1") is None
    assert client.create("batch/1", "-t", "body") == "https://pr/1"
    common = ("--repo", "owner/repo", "--base", "main", "--head", "batch/1")
    assert calls[0][:9] == ("gh", "pr", "list", *common)
    assert calls[1] == ("gh", "pr", "create", *common, "--title=-t", "--body-file", "-")
    with pytest.raises(ValueError):
        GhPullRequests("--web")


def test_publisher_source_has_no_merge_path() -> None:
    """Every string and called name in the publisher stays inside push and pull requests."""
    assert ticket_publisher.__file__
    tree = ast.parse(Path(ticket_publisher.__file__).read_text())
    docs = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    strings = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs
    }
    banned = ("merge", "--auto", "--force", "--delete", "--mirror", "--admin", "api", "graphql")
    assert not [s for s in strings if s in banned or s.startswith(("+", "refs/heads/main"))]
    assert not [s for s in strings if "merge" in s.casefold()]
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert {n for n in names if "merge" in n.casefold()} == {"MERGE_READY"}
    actions = [
        node.args[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_gh"
    ]
    assert {a.value for a in actions if isinstance(a, ast.Constant)} == {"list", "create"}
    assert len(actions) == 2


# --- store and metrics ------------------------------------------------------


def test_store_guards(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    entry = lab.write("T1")
    for kind in ("", "state", "batch"):
        with pytest.raises(ValueError):
            lab.store.append(entry, kind, {})
    for base_sha in ("main", "b" * 40):
        with pytest.raises(ValueError):
            lab.store.return_batch_to_checking([entry], base_sha)
    with pytest.raises(ValueError):
        lab.store.batch([entry], {})
    with pytest.raises(ValueError):
        lab.store.hold(entry, "")
    with pytest.raises(ValueError):
        lab.store.push_intents([], "batch/1", lab.base)
    lab.store.hold(entry, "why")
    assert lab.entry("T1").feedback == "why"
    with pytest.raises(ValueError, match="stale"):
        lab.store.append(entry, "note", {})


def test_batch_rejects_duplicates(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    entry = lab.entry("T1")
    with pytest.raises(ValueError, match="duplicates"):
        lab.store.batch([entry, entry], {})
    with pytest.raises(ValueError, match="duplicates"):
        lab.store.return_batch_to_checking([entry, entry], lab.base)
    assert lab.states() == {"T1": State.MERGE_READY} and not lab.store.records("batch")


@pytest.mark.parametrize(
    "branch",
    ["", "-f", "--force", "batch/*", "batch/?", "batch/[a]", "batch/-f", "a/../b", "a b", "a\n"],
)
def test_create_branch_refuses_unsafe_names(lab: Lab, branch: str) -> None:
    with pytest.raises(GitError, match="branch name"):
        ticket_git.create_branch(lab.repo, branch, lab.base)


@pytest.mark.parametrize("sha", ["", "main", "HEAD", "--force", "a" * 39, "A" * 40])
def test_git_helpers_need_a_full_sha(lab: Lab, sha: str) -> None:
    with pytest.raises(GitError, match="full commit SHA"):
        ticket_git.create_branch(lab.repo, "batch/1", sha)
    with pytest.raises(GitError, match="full commit SHA"), ticket_git.fresh_checkout(lab.repo, sha):
        pass
    assert git(lab.repo, "branch", "--list", "batch/*") == ""


def test_approval_wait_metrics(lab: Lab) -> None:
    def wait() -> tuple[int, float | None]:
        report = build_report(lab.store, started_at=0, ended_at=lab.now)
        age = report.queue_age["approval_to_merge"]
        return age.count, age.p95

    lab.seed(lab.ticket(1))
    lab.ready("T1")
    lab.now += 30
    assert wait() == (1, 30)
    lab.store.advance(lab.entry("T1"), State.BATCHED)
    lab.now += 30
    assert wait() == (1, 60)
    lab.store.return_batch_to_checking([lab.entry("T1")], lab.base)
    assert wait() == (0, None)
    lab.store.advance(lab.entry("T1"), State.REVIEW)
    lab.store.advance(lab.entry("T1"), State.MERGE_READY)
    lab.store.advance(lab.entry("T1"), State.BATCHED)
    # The clock steps back before the merge.
    lab.now -= 500
    lab.store.record_merged([lab.entry("T1")])
    assert wait() == (1, 0)


def test_merges_older_than_the_journal_are_counted(lab: Lab) -> None:
    batch = lab.batch(1)
    merge_batch(lab, batch)
    lab.builder(ContentVerifier()).refresh(batch)
    lab.store.seed([lab.ticket(2)])
    with sqlite3.connect(lab.store.path) as db:
        db.execute("UPDATE tickets SET state='merged' WHERE id='T2'")
    report = build_report(lab.store, started_at=0, ended_at=3600)
    assert report.merged == 2 and report.merged_per_hour == 2


def test_empty_run_metrics(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    report = build_report(store, started_at=5, ended_at=5)
    assert report.merged_per_hour is None and report.list_usd_per_merge is None
    assert report.rework_rate is report.revert_rate is report.bad_ticket_rate is None
    assert report.escape_rate is None and report.queue_age["review"].p95 is None
    assert report.cash_usd == 0
    json.dumps(report.to_json(), allow_nan=False)
    assert "Verified merged tickets per hour: n/a" in render_report(report)
    assert build_report(store, started_at=0, ended_at=3600).merged_per_hour == 0
    with pytest.raises(ValueError):
        build_report(store, started_at=5, ended_at=4)


def test_metrics_for_a_synthetic_run(lab: Lab) -> None:
    lab.seed(*(lab.ticket(n) for n in (1, 2, 3, 4)))
    lab.write("T1")
    lab.now += 60
    lab.review("T1")
    lab.write("T2", "'BROKEN'")
    lab.review("T2")
    lab.write("T3")
    lab.review("T3", FakeClient(OPUS, REJECT.replace("m1", "m3")))
    lab.write("T3", "3")
    lab.review("T3")
    claimed = lab.store.claim()
    assert claimed and claimed.ticket.id == "T4"
    lab.store.hold(claimed, "the premise is wrong")
    lab.now += 40
    builder = lab.builder(ContentVerifier((frozenset({"BROKEN"}),)))
    batch = builder.build().batch
    assert batch and batch.tickets == ("T1", "T3")
    lab.now += 100
    git(lab.repo, "merge", "-q", batch.branch)
    git(lab.repo, "push", "-q", "origin", "main")
    assert builder.refresh(batch).status is BatchStatus.MERGED
    merged_at = lab.now

    charges = lab.store.charges()
    assert len(charges) == 4
    window = ticket_metrics.REVERT_WINDOW_SECONDS
    cash = {charge.key: 0.25 for charge in charges}
    report = build_report(
        lab.store,
        started_at=merged_at - 7200,
        ended_at=merged_at,
        cash_usd_by_call=cash,
        external_spend=[ExternalSpend("planning", list_usd=2.0, cash_usd=1.0)],
        rejected_at_admission=["T9"],
        reverts=[
            Revert("T1", merged_at + window),
            Revert("T3", merged_at + window + 1),
            Revert("T2", merged_at),
        ],
    )
    assert report.merged == 2 and report.merged_per_hour == 1.0
    listed = 2.0 + sum(charge.cents for charge in charges) / 100
    assert report.list_usd_per_merge and report.cash_usd
    assert report.rework_rate and report.escape_rate
    assert isclose(report.list_usd, listed)
    assert isclose(report.list_usd_per_merge, listed / 2)
    assert isclose(report.cash_usd, 2.0) and report.cash_usd_per_merge == 1.0
    assert (report.reviewed, report.reworked) == (3, 2)
    assert isclose(report.rework_rate, 2 / 3)
    assert (report.reverted, report.revert_rate) == (1, 0.5)
    assert (report.submitted, report.bad_tickets, report.bad_ticket_rate) == (5, 2, 0.4)
    assert (report.passed_checks, report.escaped) == (3, 1)
    assert isclose(report.escape_rate, 1 / 3)
    review = report.queue_age["review"]
    assert (review.count, review.p50, review.p95) == (4, 0, 60)
    approval_age = report.queue_age["approval_to_merge"]
    assert (approval_age.count, approval_age.p50, approval_age.p95) == (2, 140, 140)
    text = render_report(report)
    assert "per hour: 1.00" in text and "Revert rate, 14 days: 50.0% (1 of 2)" in text

    partial = build_report(lab.store, started_at=0, ended_at=merged_at)
    assert partial.cash_usd is None and partial.calls_without_cash == 4
    assert partial.list_usd > 0 and "unknown cash cost: 4" in render_report(partial)


def test_stop_during_recheck_validation_records_no_failure(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    lab.store.return_batch_to_checking([lab.entry("T1")], lab.base)

    def stop_on_validate(*_args: object, **_kwargs: object) -> object:
        lab.store.stop_file.write_text("stop", encoding="utf-8")
        return SimpleNamespace(ok=False, reason="conflict")

    monkeypatch.setattr(tr, "validate_candidate_patch", stop_on_validate)
    state = tr.recheck(
        lab.store,
        lab.repo,
        lab.entry("T1"),
        lambda _t, _p: pytest.fail("run_check must not execute after STOP"),
    )
    assert state is State.CHECKING
    assert lab.entry("T1").state is State.CHECKING
    assert lab.entry("T1").failures == 0
    assert lab.store.records("recheck_failed") == ()
    report = build_report(lab.store, started_at=0, ended_at=lab.now + 10)
    assert report.reworked == 0


def test_retry_atomic_record_blocked_by_stop(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    lab.store.return_batch_to_checking([lab.entry("T1")], lab.base)
    lab.store.stop_file.write_text("stop", encoding="utf-8")
    with pytest.raises(ValueError, match="run stopped"):
        lab.store.retry(
            lab.entry("T1"),
            "patch failed",
            record=("recheck_failed", {"reason": "conflict"}),
        )
    assert lab.entry("T1").state is State.CHECKING
    assert lab.store.records("recheck_failed") == ()


def test_review_releases_confirmed_zero_and_unbilled(lab: Lab) -> None:
    lab.seed(lab.ticket(1))
    lab.write("T1")
    client = FakeClient(OPUS, LLMClientError("no", billing="not_billed"), APPROVE, usd=0.0)
    assert lab.review("T1", client).status is ReviewStatus.UNAVAILABLE
    assert lab.review("T1", client).status is ReviewStatus.APPROVED
    assert [c.cents for c in lab.store.charges()] == [0, 0]
