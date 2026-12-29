// covered_files: src/swarmlab/core/srps_harness_rsi.py, src/swarmlab/contracts/publication.py, src/swarmlab/contracts/research_ticket.py, src/swarmlab/telemetry/research_pub_verifier.py, src/swarmlab/rsi/harness_rsi.py, src/swarmlab/rsi/promotion_gate.py, src/swarmlab/rsi/promotion_ledger.py, src/swarmlab/rsi/rollback_guard.py
// last_checked_digest: af05d49d255c25d2870bb27029defa5b698ea60bf7eb907e0d404aa898ed952b
// Two independent lanes. p models research_ticket admission, research receipts, and SRPS
// publication verification (key separation, recomputation binding, held-out blinding,
// claim support, and audit/empirical completeness). r models the outer-loop harness RSI
// lifecycle: blinded proposer admission, train/holdout promotion gates with recomputation
// matching, monotonic append-only promotion ledger, and anchored post-promotion rollback
// guard preserving the latest verified baseline while excluding retired artifacts.
//
// Abstracts cryptographic signatures, exact floating-point tolerances, file locking, and
// filesystem atomicity into exact boolean/symbolic decision inputs matching the pure
// functions in src/swarmlab/core/srps_harness_rsi.py.
module srps_harness_rsi_lifecycle {
  type PubLane = {
    phase: str,
    kind: str,
    output_mode: str,
    ticket_fields_ok: bool,
    job_passed: bool,
    receipt_published: bool,
    truth_claimed: bool,
    track: str,
    heldout_status: str,
    fault: str,
    key_overlap: bool,
    recomp_match: bool,
    heldout_leak: bool,
    claims_ok: bool,
    audit_complete: bool,
    position: int
  }

  type LedgerItem = {
    seq: int,
    kind: str,
    artifact: int,
    prev: int,
    returns_to: int,
    decision_id: int,
    train: str, holdout: str, required: bool, matched: bool, evaluated_base: int, bound: bool, backed: bool, green: bool
  }

  type RsiLane = {
    incumbent: int,
    next_artifact: int,
    proposer_saw_heldout: bool, visible_result: str,
    proposer_blocked: bool,
    gate_refused: bool,
    ledger: List[LedgerItem],
    accepted: Set[int],
    trusted_head_len: int,
    next_decision: int,
    used_artifacts: Set[int],
    retired: Set[int],
    eval_phase: str,
    cand_id: int,
    cand_incumbent: int,
    cand_rights: str,
    recomp_ok: bool,
    train_verdict: str,
    holdout_required: bool,
    holdout_verdict: str,
    guard_looks: int,
    guard_anchored: bool,
    guard_prefix_ok: bool,
    guard_evidence_clean: bool,
    guard_regressed: bool,
    guard_verdict: str,
    guard_target_artifact: int,
    guard_target_seq: int,
    earlier_regression: bool
  }

  var p: PubLane
  var r: RsiLane

  val pubFaults = Set("none", "key_overlap", "hash_mismatch", "recomp_mismatch", "heldout_leak", "bad_claim", "incomplete_audit")
  val rightsOpen = "open_weight_oss"
  val rightsClosed = "closed_frontier_quarantined"
  val maxLedger = 4
  val maxLooks = 2

  val genesisItem: LedgerItem = {
    seq: 1,
    kind: "promotion",
    artifact: 0,
    prev: -1,
    returns_to: 0,
    decision_id: 1,
    train: "PROMOTE", holdout: "PASS", required: true, matched: true, evaluated_base: -1, bound: true, backed: true, green: true
  }

  action init = all {
    p' = {
      phase: "draft",
      kind: "none",
      output_mode: "none",
      ticket_fields_ok: false,
      job_passed: false,
      receipt_published: false,
      truth_claimed: false,
      track: "none",
      heldout_status: "none",
      fault: "none",
      key_overlap: false,
      recomp_match: true,
      heldout_leak: false,
      claims_ok: true,
      audit_complete: true,
      position: 0
    },
    r' = {
      incumbent: 0,
      next_artifact: 1,
      proposer_saw_heldout: false,
      proposer_blocked: false,
      gate_refused: false,
      ledger: List(genesisItem),
      accepted: Set(1),
      trusted_head_len: 1,
      next_decision: 2,
      used_artifacts: Set(0),
      retired: Set(),
      eval_phase: "idle",
      visible_result: "NOT_RUN", cand_id: 0,
      cand_incumbent: 0,
      cand_rights: rightsOpen,
      recomp_ok: true,
      train_verdict: "none",
      holdout_required: true,
      holdout_verdict: "none",
      guard_looks: 0,
      guard_anchored: false,
      guard_prefix_ok: false,
      guard_evidence_clean: false,
      guard_regressed: false,
      guard_verdict: "none",
      guard_target_artifact: -1,
      guard_target_seq: 0,
      earlier_regression: false
    }
  }

  // -------------------------------------------------------------------------
  // Lane 1: Research ticket + SRPS publication verification
  // -------------------------------------------------------------------------

  pure def ticketValid(kind: str, mode: str, fieldsOk: bool): bool =
    fieldsOk and (
      (kind == "research" and mode == "markdown_brief")
      or (kind == "scrape" and mode == "structured_records")
    )

  action lintTicket = all {
    p.phase == "draft",
    nondet scenario = Set("research_ok", "scrape_ok", "mode_mismatch", "bad_fields").oneOf()
    val kind = if (scenario == "scrape_ok") "scrape" else "research"
    val mode = if (scenario == "scrape_ok" or scenario == "mode_mismatch") "structured_records" else "markdown_brief"
    val fieldsOk = scenario != "bad_fields"
    val ok = ticketValid(kind, mode, fieldsOk)
    p' = { ...p,
      phase: if (ok) "ticket_ok" else "refused",
      kind: kind,
      output_mode: mode,
      ticket_fields_ok: fieldsOk
    }
  }

  action issueReceipt = all {
    p.phase == "ticket_ok",
    nondet scenario = Set("pass_ok", "fail_ok", "fail_published", "incomplete_pass", "truth_claimed").oneOf()
    val passed = scenario == "pass_ok" or scenario == "incomplete_pass" or scenario == "truth_claimed"
    val published = scenario == "pass_ok" or scenario == "fail_published" or scenario == "truth_claimed"
    val evidenceOk = scenario != "incomplete_pass"
    val truthClaimed = scenario == "truth_claimed"
    val ok = not(truthClaimed) and (
      if (passed) (published and evidenceOk)
      else (not(published) and evidenceOk)
    )
    p' = if (ok)
      { ...p,
        phase: "receipt_ok",
        job_passed: passed,
        receipt_published: published,
        truth_claimed: truthClaimed
      }
    else
      { ...p,
        phase: "refused",
        job_passed: false,
        receipt_published: false,
        truth_claimed: false
      }
  }

  action buildBundle = all {
    p.phase == "receipt_ok",
    p.job_passed,
    nondet track = Set("executable", "empirical").oneOf()
    nondet heldout = Set("sealed", "public").oneOf()
    p' = { ...p,
      phase: "bundled",
      track: track,
      heldout_status: heldout,
      fault: "none",
      key_overlap: false,
      recomp_match: true,
      heldout_leak: false,
      claims_ok: true,
      audit_complete: track == "executable",
      position: 0
    }
  }

  pure def injectPubFault(cur: PubLane, fault: str): PubLane =
    if (fault == "key_overlap") { ...cur, fault: fault, key_overlap: true }
    else if (fault == "recomp_mismatch" or fault == "hash_mismatch") { ...cur, fault: fault, recomp_match: false }
    else if (fault == "heldout_leak") { ...cur, fault: fault, heldout_leak: true }
    else if (fault == "bad_claim") { ...cur, fault: fault, claims_ok: false }
    else if (fault == "incomplete_audit") { ...cur, fault: fault, audit_complete: false }
    else { ...cur, fault: "none" }

  action beginVerify = all {
    p.phase == "bundled",
    nondet fault = pubFaults.oneOf()
    p' = { ...injectPubFault(p, fault), phase: "checking", position: 0 }
  }

  action checkStep = all {
    p.phase == "checking",
    if (p.position == 0)
      p' = if (not(p.key_overlap)) p.with("position", 1) else p.with("phase", "refused")
    else if (p.position == 1)
      p' = if (p.recomp_match) p.with("position", 2) else p.with("phase", "refused")
    else if (p.position == 2)
      p' = if (not(p.heldout_leak)) p.with("position", 3) else p.with("phase", "refused")
    else if (p.position == 3)
      p' = if (p.claims_ok) p.with("position", 4) else p.with("phase", "refused")
    else
      p' = if (p.audit_complete and p.track == "executable")
        { ...p, phase: "valid", position: 5 }
      else
        p.with("phase", "incomplete")
  }

  val pubEnded =
    p.phase == "valid"
    or p.phase == "incomplete"
    or p.phase == "refused"
    or (p.phase == "receipt_ok" and not(p.job_passed))

  action pubStep = any {
    lintTicket,
    issueReceipt,
    buildBundle,
    beginVerify,
    checkStep,
    all { pubEnded, p' = p }
  }

  // -------------------------------------------------------------------------
  // Lane 2: Outer-loop harness RSI promotion, ledger, and rollback guard
  // -------------------------------------------------------------------------

  pure def eligibleBaselineIndex(ledger: List[LedgerItem], retired: Set[int], accepted: Set[int]): int =
    if (ledger.length() < 2) -1
    else
      val tip = ledger[ledger.length() - 1]
      if (accepted.contains(tip.seq) or retired.contains(tip.artifact)) -1
      else 0.to(ledger.length() - 2).fold(-1, (acc, i) =>
        val entry = ledger[i]
        if (
          accepted.contains(entry.seq)
          and not(retired.contains(entry.artifact))
          and entry.artifact != tip.artifact
          and i > acc
        ) i
        else acc
      )

  pure def resetCandidate(cur: RsiLane, nextPhase: str): RsiLane = {
    ...cur,
    eval_phase: nextPhase,
    visible_result: "NOT_RUN", cand_id: 0,
    cand_incumbent: 0,
    cand_rights: rightsOpen,
    recomp_ok: true,
    train_verdict: "none",
    holdout_required: true,
    holdout_verdict: "none"
  }

  pure def resetGuard(cur: RsiLane, nextPhase: str): RsiLane = {
    ...cur,
    eval_phase: nextPhase,
    guard_looks: 0,
    guard_anchored: false,
    guard_prefix_ok: false,
    guard_evidence_clean: false,
    guard_regressed: false,
    guard_verdict: "none",
    guard_target_artifact: -1,
    guard_target_seq: 0,
    earlier_regression: false
  }

  action proposeBlocked = all {
    r.eval_phase == "idle",
    r.ledger.length() < maxLedger,
    r.next_artifact <= 2,
    r' = r.with("proposer_blocked", true)
  }

  action proposeTrain = all {
    r.eval_phase == "idle",
    r.ledger.length() < maxLedger,
    r.next_artifact <= 2,
    nondet rights = Set(rightsOpen, rightsClosed).oneOf()
    nondet reqHoldout = Set(false, true).oneOf()
    r' = { ...r,
      eval_phase: "proposed",
      cand_id: r.next_artifact,
      cand_incumbent: r.incumbent,
      cand_rights: rights,
      recomp_ok: true,
      train_verdict: "none",
      holdout_required: reqHoldout,
      holdout_verdict: "none"
    }
  }

  action evalTrain = all {
    r.eval_phase == "proposed",
    nondet mode = Set("insufficient", "recomp_mismatch", "reject", "promote").oneOf()
    val recomp = mode != "recomp_mismatch"
    val verdict = if (mode == "insufficient") "INSUFFICIENT_DATA"
      else if (mode == "promote") "PROMOTE"
      else "REJECT"
    r' = { ...r,
      eval_phase: "train_checked",
      recomp_ok: recomp,
      train_verdict: verdict
    }
  }

  action evalHoldout = all {
    r.eval_phase == "train_checked",
    nondet mode = Set("skip", "pass", "fail").oneOf()
    val verdict = if (mode == "pass") "PASS" else if (mode == "fail") "FAIL" else "none"
    r' = { ...r, eval_phase: "holdout_checked", holdout_verdict: verdict, visible_result: if (mode == "skip") "NOT_RUN" else verdict }
  }

  action promoteCandidate = all {
    r.eval_phase == "holdout_checked",
    nondet choice = Set("ok", "unbound", "no_backup", "stale", "reuse").oneOf()
    val evaluated = if (choice == "stale") -1 else r.cand_incumbent
    val candidate = if (choice == "reuse") 0 else r.cand_id
    val armBound = choice != "unbound"
    val backupOk = choice != "no_backup"
    val holdoutOk = if (r.holdout_required) r.holdout_verdict == "PASS"
      else r.holdout_verdict != "FAIL"
    val admitted =
      r.train_verdict == "PROMOTE"
      and r.recomp_ok
      and holdoutOk
      and r.cand_rights == rightsOpen
      and evaluated == r.incumbent
      and candidate != r.incumbent
      and not(r.used_artifacts.contains(candidate))
      and armBound
      and backupOk
    if (not(admitted))
      r' = { ...resetCandidate(r, "idle"), gate_refused: true }
    else
      val entry: LedgerItem = { ...genesisItem,
        seq: r.ledger.length() + 1,
        kind: "promotion",
        artifact: r.cand_id,
        prev: r.incumbent,
        returns_to: 0,
        decision_id: r.next_decision,
        train: r.train_verdict, holdout: r.holdout_verdict, required: r.holdout_required,
        matched: r.recomp_ok, evaluated_base: r.cand_incumbent, bound: armBound, backed: backupOk, green: r.cand_rights == rightsOpen
      }
      val nextLedger = r.ledger.append(entry)
      val promoted = { ...resetCandidate(r, "monitoring"),
        incumbent: r.cand_id,
        next_artifact: r.cand_id + 1,
        ledger: nextLedger,
        trusted_head_len: nextLedger.length(),
        next_decision: r.next_decision + 1,
        used_artifacts: r.used_artifacts.union(Set(r.cand_id))
      }
      r' = resetGuard(promoted, "monitoring")
  }

  action monitorLook = all {
    r.eval_phase == "monitoring",
    r.guard_looks < maxLooks,
    r.guard_verdict != "ROLLBACK",
    nondet scenario = Set(
      "unanchored",
      "bad_prefix",
      "clean_hold",
      "minor_warn",
      "unconfirmed_regression",
      "clean_rollback"
    ).oneOf()
    val anchored = scenario != "unanchored"
    val prefixOk = scenario != "bad_prefix"
    val baseIdx = eligibleBaselineIndex(r.ledger, r.retired, r.accepted)
    if (not(anchored) or not(prefixOk) or baseIdx < 0)
      r' = { ...r,
        guard_anchored: anchored,
        guard_prefix_ok: prefixOk,
        guard_evidence_clean: false,
        guard_regressed: false,
        guard_verdict: "REFUSED",
        guard_target_artifact: -1,
        guard_target_seq: 0
      }
    else
      val baseItem = r.ledger[baseIdx]
      val clean = scenario != "unconfirmed_regression"
      val regressed = scenario == "clean_rollback" or scenario == "unconfirmed_regression"
      val minor = scenario == "minor_warn"
      val lookVerdict =
        if (regressed and clean) "ROLLBACK"
        else if (regressed or not(clean) or minor) "WARN"
        else "HOLD"
      val finalVerdict =
        if (r.earlier_regression and lookVerdict != "ROLLBACK") "WARN"
        else lookVerdict
      r' = { ...r,
        guard_looks: r.guard_looks + 1,
        guard_anchored: true,
        guard_prefix_ok: true,
        guard_evidence_clean: clean,
        guard_regressed: regressed,
        guard_verdict: finalVerdict,
        guard_target_artifact: if (finalVerdict == "ROLLBACK") baseItem.artifact else -1,
        guard_target_seq: if (finalVerdict == "ROLLBACK") baseItem.seq else 0,
        earlier_regression: r.earlier_regression or regressed
      }
  }

  action acceptBaseline = all {
    r.eval_phase == "monitoring",
    r.guard_verdict == "HOLD",
    r' = resetGuard(r.with("accepted", r.accepted.union(Set(r.ledger.length()))), "idle")
  }

  action executeRollback = all {
    r.eval_phase == "monitoring",
    r.guard_verdict == "ROLLBACK",
    r.ledger.length() < maxLedger,
    val targetArt = r.guard_target_artifact
    val targetSeq = r.guard_target_seq
    val validTarget =
      targetSeq >= 1
      and targetSeq <= r.ledger.length()
      and r.ledger[targetSeq - 1].artifact == targetArt
      and targetArt != r.incumbent
    if (not(validTarget))
      r' = resetGuard(r, "idle")
    else
      val newlyRetired = targetSeq.to(r.ledger.length() - 1).fold(Set(), (acc, i) =>
        if (r.ledger[i].artifact != targetArt) acc.union(Set(r.ledger[i].artifact)) else acc
      )
      val rbItem: LedgerItem = { ...genesisItem,
        seq: r.ledger.length() + 1,
        kind: "rollback",
        artifact: targetArt,
        prev: r.incumbent,
        returns_to: targetSeq,
        decision_id: r.next_decision,
        evaluated_base: r.incumbent
      }
      val nextLedger = r.ledger.append(rbItem)
      val rolled = { ...r,
        incumbent: targetArt,
        ledger: nextLedger,
        trusted_head_len: nextLedger.length(),
        next_decision: r.next_decision + 1,
        retired: r.retired.union(newlyRetired)
      }
      r' = resetGuard(rolled, "idle")
  }

  action closeWarn = all {
    r.eval_phase == "monitoring",
    r.guard_verdict == "WARN",
    r.guard_looks == maxLooks,
    r' = resetGuard(r, "idle")
  }

  val rsiStutter =
    (r.eval_phase == "idle" and (r.ledger.length() >= maxLedger or r.next_artifact > 2))
    or (
      r.eval_phase == "monitoring"
      and (
        (r.guard_verdict == "ROLLBACK" and r.ledger.length() >= maxLedger)
        or (
          r.guard_looks == maxLooks
          and r.guard_verdict != "HOLD"
          and r.guard_verdict != "WARN"
          and r.guard_verdict != "ROLLBACK"
        )
      )
    )

  action rsiStep = any {
    proposeBlocked,
    proposeTrain,
    evalTrain,
    all { r.eval_phase == "train_checked", r' = r.with("visible_result", "NOT_RUN") },
    evalHoldout,
    promoteCandidate,
    monitorLook,
    acceptBaseline,
    executeRollback,
    closeWarn,
    all { rsiStutter, r' = r }
  }

  action step = any {
    all { pubStep, r' = r },
    all { rsiStep, p' = p }
  }

  // -------------------------------------------------------------------------
  // Safety invariants (14)
  // -------------------------------------------------------------------------

  val pubPastTicket =
    Set("ticket_ok", "receipt_ok", "bundled", "checking", "valid", "incomplete").contains(p.phase)
  val pubValid = p.phase == "valid"

  // Lane 1 (SRPS publication & research ticket)
  val inv_ticket_mode_valid =
    not(pubPastTicket) or ticketValid(p.kind, p.output_mode, p.ticket_fields_ok)
  val inv_failed_research_no_publish =
    (p.job_passed or not(p.receipt_published)) and not(p.truth_claimed)
  val inv_publisher_witness_disjoint = not(pubValid) or not(p.key_overlap)
  val inv_publication_recomputation_bound = not(pubValid) or p.recomp_match
  val inv_heldout_unleaked = not(pubValid) or not(p.heldout_leak)
  val inv_claims_supported = not(pubValid) or p.claims_ok
  val inv_incomplete_never_valid =
    not(pubValid) or (p.audit_complete and p.track == "executable")

  // Lane 2 (Harness RSI promotion, blinding, ledger & rollback guard)
  val inv_proposer_blinded = not(r.proposer_saw_heldout) and (r.visible_result == "NOT_RUN" or
    (r.eval_phase == "holdout_checked" and r.visible_result == r.holdout_verdict and Set("PASS", "FAIL").contains(r.visible_result)))

  val inv_promotion_fail_closed =
    r.ledger.indices().forall(i =>
      val row = r.ledger[i]
      row.kind != "promotion" or (row.train == "PROMOTE" and row.matched and row.green
        and row.bound and row.backed and row.evaluated_base == row.prev
        and (row.holdout == "PASS" or (not(row.required) and row.holdout == "none")))
    )

  val inv_ledger_monotonic_chain =
    r.ledger.length() >= r.trusted_head_len
    and r.ledger.indices().forall(i =>
      r.ledger[i].seq == i + 1
      and (i == 0 or r.ledger[i].prev == r.ledger[i - 1].artifact)
      and r.ledger.indices().forall(j =>
        j == i or r.ledger[j].decision_id != r.ledger[i].decision_id
      )
      and (
        r.ledger[i].kind != "promotion"
        or 0.to(i - 1).forall(k => r.ledger[k].artifact != r.ledger[i].artifact)
      )
    )

  val referenceIndex = eligibleBaselineIndex(r.ledger, r.retired, r.accepted)
  val inv_rollback_target_verified =
    (r.guard_verdict != "ROLLBACK" or r.retired.contains(r.guard_target_artifact) or
      (referenceIndex >= 0 and r.guard_target_seq == referenceIndex + 1 and r.guard_target_artifact == r.ledger[referenceIndex].artifact)) and
    r.ledger.indices().forall(i =>
      r.ledger[i].kind != "rollback"
      or (
        r.ledger[i].returns_to >= 1
        and r.ledger[i].returns_to <= i
        and r.ledger[r.ledger[i].returns_to - 1].artifact == r.ledger[i].artifact
        and r.accepted.contains(r.ledger[i].returns_to)
        and r.ledger[i].artifact != r.ledger[i].prev
      )
    )

  val inv_rollback_guard_anchored =
    r.guard_verdict != "ROLLBACK"
    or (
      r.guard_anchored
      and r.guard_prefix_ok
      and r.guard_looks >= 1
      and r.guard_evidence_clean
      and r.guard_regressed
      and r.guard_target_artifact >= 0
      and r.guard_target_artifact != r.incumbent
    )

  val inv_earlier_regression_sticky =
    not(r.earlier_regression) or r.guard_verdict != "HOLD"

  val inv_retired_artifacts_excluded =
    not(r.retired.contains(r.guard_target_artifact))
    and r.ledger.indices().forall(i =>
      r.ledger[i].kind != "rollback" or not(r.retired.contains(r.ledger[i].artifact))
    )

  // -------------------------------------------------------------------------
  // Non-vacuous witnesses
  // -------------------------------------------------------------------------

  val pubVerifiedValid = p.phase == "valid"
  val pubEmpiricalIncomplete = p.phase == "incomplete" and p.track == "empirical"
  val pubKeyOverlapRefused = p.phase == "refused" and p.fault == "key_overlap"
  val pubRecompRefused = p.phase == "refused" and p.fault == "recomp_mismatch"
  val pubHeldoutLeakRefused = p.phase == "refused" and p.fault == "heldout_leak"
  val pubClaimRefused = p.phase == "refused" and p.fault == "bad_claim"
  val proposerBlindedRefusal = r.proposer_blocked
  val promotionRefused = r.gate_refused
  val promotionSucceeded = r.ledger.length() >= 2 and r.ledger[1].kind == "promotion"
  val baselineAccepted = r.ledger.length() >= 2 and r.accepted.contains(2)
  val rollbackExecuted = r.ledger.indices().exists(i => r.ledger[i].kind == "rollback")
  val stickyEarlierWarn = r.earlier_regression and r.guard_verdict == "WARN" and r.guard_looks == 2
  val guardRefusedUnanchored = r.guard_verdict == "REFUSED" and not(r.guard_anchored)
  val retiredArtifactPreserved = r.retired.size() > 0 and r.incumbent == 0

  // -------------------------------------------------------------------------
  // Named deliberate fault controls (each breaks ONLY its target invariant)
  // -------------------------------------------------------------------------

  action skipPubCheck = all {
    p' = if (p.position == 4) { ...p, phase: "valid", position: 5 }
      else p.with("position", p.position + 1),
    r' = r
  }

  action buggyTicketModeStep =
    if (p.phase == "draft")
      all {
        p' = { ...p, phase: "ticket_ok", kind: "research", output_mode: "structured_records", ticket_fields_ok: true },
        r' = r
      }
    else step

  action buggyFailedPublishStep =
    if (p.phase == "ticket_ok")
      all {
        p' = { ...p, phase: "receipt_ok", job_passed: false, receipt_published: true, truth_claimed: false },
        r' = r
      }
    else step

  action buggyKeyOverlapStep =
    if (p.phase == "checking" and p.position == 0 and p.key_overlap) skipPubCheck else step

  action buggyRecompStep =
    if (p.phase == "checking" and p.position == 1 and not(p.recomp_match)) skipPubCheck else step

  action buggyHeldoutLeakStep =
    if (p.phase == "checking" and p.position == 2 and p.heldout_leak) skipPubCheck else step

  action buggyBadClaimStep =
    if (p.phase == "checking" and p.position == 3 and not(p.claims_ok)) skipPubCheck else step

  action buggyIncompleteValidStep =
    if (p.phase == "checking" and p.position == 4 and (not(p.audit_complete) or p.track == "empirical"))
      skipPubCheck
    else step

  action buggyUnblindProposerStep =
    if (r.eval_phase == "idle")
      all { r' = r.with("proposer_saw_heldout", true), p' = p }
    else step

  action buggyGateBypassStep =
    if (r.eval_phase == "holdout_checked" and r.holdout_verdict == "FAIL" and r.ledger.length() < maxLedger)
      val entry: LedgerItem = { ...genesisItem,
        seq: r.ledger.length() + 1,
        kind: "promotion",
        artifact: r.cand_id,
        prev: r.incumbent,
        returns_to: 0,
        decision_id: r.next_decision,
        holdout: r.holdout_verdict, evaluated_base: r.incumbent
      }
      val nextLedger = r.ledger.append(entry)
      all {
        r' = resetGuard({ ...resetCandidate(r, "monitoring"),
          incumbent: r.cand_id,
          next_artifact: r.cand_id + 1,
          ledger: nextLedger,
          trusted_head_len: nextLedger.length(),
          next_decision: r.next_decision + 1,
          used_artifacts: r.used_artifacts.union(Set(r.cand_id))
        }, "monitoring"),
        p' = p
      }
    else step

  action buggyLedgerReuseStep =
    if (r.eval_phase == "idle" and r.incumbent == 1 and r.ledger.length() < maxLedger)
      val entry: LedgerItem = { ...genesisItem,
        seq: r.ledger.length() + 1,
        kind: "promotion",
        artifact: 0,
        prev: r.incumbent,
        returns_to: 0,
        decision_id: r.next_decision,
        evaluated_base: r.incumbent
      }
      val nextLedger = r.ledger.append(entry)
      all {
        r' = { ...r,
          incumbent: 0,
          ledger: nextLedger,
          trusted_head_len: nextLedger.length(),
          next_decision: r.next_decision + 1
        },
        p' = p
      }
    else step

  action buggyLedgerTruncateStep =
    if (r.ledger.length() >= 2)
      all {
        r' = r.with("ledger", List(r.ledger[0])),
        p' = p
      }
    else step

  action buggyUnverifiedRollbackStep =
    if (r.eval_phase == "monitoring" and r.ledger.length() == 2 and not(r.accepted.contains(2)))
      val rbItem: LedgerItem = { ...genesisItem,
        seq: 3,
        kind: "rollback",
        artifact: r.incumbent,
        prev: r.incumbent,
        returns_to: 2,
        decision_id: r.next_decision,
        evaluated_base: r.incumbent
      }
      val nextLedger = r.ledger.append(rbItem)
      all {
        r' = resetGuard({ ...r,
          ledger: nextLedger,
          trusted_head_len: nextLedger.length(),
          next_decision: r.next_decision + 1
        }, "idle"),
        p' = p
      }
    else step

  action buggyUnanchoredRollbackStep =
    if (r.eval_phase == "monitoring" and r.guard_looks == 0 and eligibleBaselineIndex(r.ledger, r.retired, r.accepted) >= 0)
      val baseItem = r.ledger[eligibleBaselineIndex(r.ledger, r.retired, r.accepted)]
      all {
        r' = { ...r,
          guard_anchored: false,
          guard_prefix_ok: true,
          guard_evidence_clean: true,
          guard_regressed: true,
          guard_looks: 1,
          guard_verdict: "ROLLBACK",
          guard_target_artifact: baseItem.artifact,
          guard_target_seq: baseItem.seq,
          earlier_regression: true
        },
        p' = p
      }
    else step

  action buggyStickyHoldStep =
    if (r.eval_phase == "monitoring" and r.earlier_regression and r.guard_looks < maxLooks)
      all {
        r' = { ...r,
          guard_looks: r.guard_looks + 1,
          guard_anchored: true,
          guard_prefix_ok: true,
          guard_evidence_clean: true,
          guard_regressed: false,
          guard_verdict: "HOLD",
          guard_target_artifact: -1,
          guard_target_seq: 0
        },
        p' = p
      }
    else step

  action buggyRetiredBaselineStep =
    if (r.eval_phase == "idle" and r.retired.size() > 0)
      nondet retiredArt = r.retired.oneOf()
      all {
        r' = { ...r,
          guard_anchored: true,
          guard_prefix_ok: true,
          guard_evidence_clean: true,
          guard_regressed: true,
          guard_looks: 1,
          guard_verdict: "ROLLBACK",
          guard_target_artifact: retiredArt,
          guard_target_seq: 1,
          earlier_regression: true
        },
        p' = p
      }
    else step
}
