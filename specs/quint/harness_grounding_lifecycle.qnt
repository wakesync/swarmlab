// covered_files: src/swarmlab/core/harness_grounding.py, src/swarmlab/harness/grounding.py, src/swarmlab/harness/trajectories.py, src/swarmlab/harness/scrub.py, src/swarmlab/harness/rlvr_pilot.py
// last_checked_digest: e3533d6b63a32c291f08188467870c2877bb4246749c5bc43ac9ba049f3f8993
// Two independent lanes. g is one UI episode: elements A and B, three snapshots, two
// recorded steps, then export in order. r is one training record from build to dataset.
// Each snapshot is one observation, numbered by snaps. Grounding carries that number (seen).
// The recorder names an observation of its own (obs), and a wrong one is refused.
// Nothing carries a UI step into a training record: the harness has no such path.
// Text is a flag (raw: holds a secret), hashes are a relation (address: content or
// stale) and rewards are classes. That the detector finds a secret is assumed.
// One fault per record. All faults except "address" recompute the address, as an editor
// of the file can. Without a ledger a foreign receipt is not noticed. Swapping duplicate,
// flat and baseline is not noticed either: the inputs that tell them apart are not stored.
// Export keeps the source address after redaction (release lineage uses it), so a
// training load refuses such a row. Only the store moves a raw record to a new address.
module harness_grounding_lifecycle {
  type Row = { obs: int, seen: int, kind: str, source: str, ref: int, who: str, want: str, raw: bool }
  type Ground = { a: int, b: int, owner: List[str], snaps: int, route: str, ref: int, seen: int, want: str,
    ask: str, hits: int, pixels: bool, rows: List[Row], sent: List[Row], denied: bool }
  type Episode = { phase: str, verdict: str, improving: bool, earned: str, reward: str, raw: bool,
    scrubbed: bool, address: str, receipt: str, held: bool, leak: bool, fault: str, ledger: bool,
    referenced: bool, promoted: bool, duplicate: bool, dirty: bool, fly: bool,
    position: int, audit: str, override: bool, group: str }
  var g: Ground
  var r: Episode
  action init = all {
    g' = { a: 0, b: 0, owner: List(), snaps: 0, route: "none", ref: 0, seen: 0, want: "none",
      ask: "none", hits: 0, pixels: false, rows: List(), sent: List(), denied: false },
    r' = { phase: "draft", verdict: "none", improving: false, earned: "none", reward: "none", raw: false,
      scrubbed: false, address: "none", receipt: "match", held: false, leak: false, fault: "none",
      ledger: false, referenced: false, promoted: false, duplicate: false, dirty: false, fly: false,
      position: 0, audit: "none", override: false, group: "none" }
  }

  // Grounding lane.
  val recording = g.sent.length() == 0
  pure def source_for(kind: str): str =
    if (kind == "click_ref") "a11y_ref" else if (kind == "click_xy") "pixel_fallback" else "ungrounded"
  pure def kind_for(source: str): str =
    if (source == "a11y_ref") "click_ref" else if (source == "pixel_fallback") "click_xy" else "shell"
  def holder(ref: int): str =
    if (ref == 0) "none" else if (ref == g.a) "A" else if (ref == g.b) "B" else "gone"
  action look = all {
    recording, g.snaps < 3,
    nondet seesA = Set(true, false).oneOf()
    nondet seesB = Set(true, false).oneOf()
    val newA = seesA and g.a == 0
    val ownerA = if (newA) g.owner.append("A") else g.owner
    val newB = seesB and g.b == 0
    val owner = if (newB) ownerA.append("B") else ownerA
    g' = { ...g, snaps: g.snaps + 1, owner: owner,
      a: if (newA) ownerA.length() else if (seesA) g.a else 0,
      b: if (newB) owner.length() else if (seesB) g.b else 0 }
  }
  action ground = all {
    recording, g.snaps > 0, g.route == "none", g.rows.length() < 2,
    nondet query = Set("A", "B", "both", "nothing", "exact").oneOf()
    nondet perception = Set(true, false).oneOf()
    val hitA = g.a > 0 and (Set("A", "both").contains(query) or (query == "exact" and g.a == 1))
    val hitB = g.b > 0 and (Set("B", "both").contains(query) or (query == "exact" and g.b == 1))
    val one = hitA != hitB
    g' = { ...g, ask: query, pixels: perception, seen: g.snaps,
      hits: (if (hitA) 1 else 0) + (if (hitB) 1 else 0), ref: if (not(one)) 0 else if (hitA) g.a else g.b,
      want: if (not(one)) "none" else if (hitA) "A" else "B",
      route: if (one) "a11y_ref"
        else if (query != "exact" and not(hitA) and perception) "pixel_fallback" else "ungrounded" }
  }
  action record(checkRef: bool, checkSource: bool, checkObs: bool): bool = all {
    recording, g.route != "none", g.rows.length() < 2,
    nondet claim = Set("a11y_ref", "pixel_fallback", "ungrounded").oneOf()
    nondet obs = 1.to(g.snaps).oneOf()
    nondet raw = Set(true, false).oneOf()
    val kind = kind_for(g.route)
    val ok = (not(checkRef) or holder(g.ref) != "gone") and (not(checkSource) or claim == source_for(kind))
      and (not(checkObs) or obs == g.seen)
    val row = { obs: obs, seen: g.seen, kind: kind, source: claim, ref: g.ref,
      who: holder(g.ref), want: g.want, raw: raw }
    g' = { ...g, route: "none", ref: 0, seen: 0, want: "none", ask: "none", hits: 0, pixels: false,
      denied: g.denied or not(ok),
      rows: if (ok) g.rows.append(row) else g.rows }
  }
  action emit = all {
    g.sent.length() < g.rows.length(),
    g' = { ...g, sent: g.sent.append({ ...g.rows[g.sent.length()], raw: false }) }
  }
  action groundStep = any { look, ground, record(true, true, true), emit }

  // Record lane.
  pure val classes = Set("hostile", "vacuous", "error", "fail", "improving", "duplicate", "baseline", "flat")
  pure val faults = Set("reward", "receipt", "noreceipt", "address", "raw", "unscrubbed", "held", "leak", "duplicate")
  pure def allowed(verdict: str, improving: bool): Set[str] =
    if (verdict == "rejected_hostile") Set("hostile")
    else if (verdict == "rejected_vacuous") Set("vacuous")
    else if (verdict == "error" or verdict == "timeout") Set("error")
    else if (verdict == "fail") Set("fail")
    else if (improving) Set("improving") else Set("duplicate", "baseline", "flat")
  action build = all {
    r.phase == "draft",
    nondet verdict = Set("pass", "fail", "error", "timeout", "rejected_hostile", "rejected_vacuous").oneOf()
    nondet improving = Set(true, false).oneOf()
    nondet referenced = Set(true, false).oneOf()
    nondet promoted = Set(true, false).oneOf()
    nondet duplicate = Set(true, false).oneOf()
    nondet dirtyId = Set(true, false).oneOf()
    val earned = if (verdict == "rejected_hostile") "hostile"
      else if (verdict == "rejected_vacuous") "vacuous"
      else if (verdict == "error" or verdict == "timeout") "error"
      else if (verdict == "fail") "fail"
      else if (improving) (if (referenced) "improving" else "invalid")
      else if (duplicate) "duplicate"
      else if (promoted and not(referenced)) "baseline" else "flat"
    r' = { ...r, phase: if (earned == "invalid" or dirtyId) "refused" else "built",
      verdict: verdict, improving: improving, earned: earned, reward: earned,
      scrubbed: true, address: "content",
      referenced: referenced, promoted: promoted, duplicate: duplicate, dirty: dirtyId }
  }
  def faulted(fault: str, claimed: str): Episode = { ...r, fault: fault,
    reward: if (fault == "reward") claimed else r.reward,
    receipt: if (fault == "receipt") "other" else if (fault == "noreceipt") "none" else r.receipt,
    address: if (fault == "address") "stale" else r.address,
    raw: r.raw or fault == "raw" or fault == "unscrubbed",
    scrubbed: r.scrubbed and fault != "unscrubbed",
    held: r.held or fault == "held", leak: r.leak or fault == "leak" }
  action alter = all {
    r.phase == "built", r.fault == "none",
    nondet fault = faults.oneOf()
    nondet claimed = classes.oneOf()
    r' = faulted(fault, claimed)
  }
  val staleAfterScrub = r.raw or not(r.scrubbed) or r.address == "stale"
  // A raw record moves only from an address that matched its content.
  action store = all {
    r.phase == "built",
    nondet fly = Set(true, false).oneOf()
    val moved = not(r.scrubbed) and fly and r.address == "content"
    val stale = staleAfterScrub and not(moved)
    if (not(r.scrubbed) and not(fly)) r' = { ...r, phase: "refused", fly: fly }
    else r' = { ...r, fly: fly, raw: false, scrubbed: true, address: if (stale) "stale" else "content",
      phase: if (stale) "refused" else "stored" }
  }
  action project = all {
    r.phase == "built" or r.phase == "stored",
    nondet fly = Set(true, false).oneOf()
    if (not(r.scrubbed) and not(fly)) r' = { ...r, phase: "refused", fly: fly }
    else r' = { ...r, fly: fly, raw: false, scrubbed: true, phase: "exported",
      address: if (staleAfterScrub) "stale" else "content" }
  }
  action receive = all {
    r.phase == "exported",
    nondet ledger = Set(true, false).oneOf()
    nondet fault = faults.oneOf()
    nondet claimed = classes.oneOf()
    any {
      r' = { ...r, phase: "checking", ledger: ledger },
      all { r.fault == "none", r' = { ...faulted(fault, claimed), phase: "checking", ledger: ledger } }
    }
  }
  val passes =
    if (r.position == 0) r.scrubbed
    else if (r.position == 1) r.receipt != "none"
    else if (r.position == 2) r.address == "content"
    else if (r.position == 3) r.fault != "duplicate"
    else if (r.position == 4) not(r.held)
    else if (r.position == 5) allowed(r.verdict, r.improving).contains(r.reward)
    else if (r.position == 6) not(r.ledger) or r.receipt == "match"
    else if (r.position == 7) not(r.raw)
    else not(r.leak)
  action check = all {
    r.phase == "checking",
    if (r.position == 9) r' = r.with("phase", "admitted")
    else if (passes) r' = r.with("position", r.position + 1)
    else r' = r.with("phase", "refused")
  }
  action prepare = all {
    r.phase == "admitted",
    nondet audit = Set("none", "good", "bad").oneOf()
    nondet override = Set(true, false).oneOf()
    nondet group = Set("undersized", "zero_variance", "informative").oneOf()
    val authorized = audit == "good" or (audit == "none" and override)
    r' = { ...r, audit: audit, override: override, group: group,
      phase: if (authorized and group == "informative") "prepared" else "refused" }
  }
  val ended = r.phase == "refused" or r.phase == "prepared"
  action episodeStep = any { build, alter, store, project, receive, check, prepare, all { ended, r' = r } }

  action step = any { all { groundStep, r' = r }, all { episodeStep, g' = g } }

  val trained = r.phase == "admitted" or r.phase == "prepared"
  val inv_ref_identity = (g.a == 0 or g.owner[g.a - 1] == "A") and (g.b == 0 or g.owner[g.b - 1] == "B")
  val inv_action_hits_grounded_element = g.rows.indices().forall(i => g.rows[i].who == g.rows[i].want)
  val inv_action_keeps_observation = g.rows.indices().forall(i => g.rows[i].obs == g.rows[i].seen)
  val inv_pixels_only_without_match = g.route != "pixel_fallback" or (g.hits == 0 and g.pixels and g.ask != "exact")
  val inv_source_matches_action = g.rows.indices().forall(i => g.rows[i].source == source_for(g.rows[i].kind))
  val inv_export_keeps_pairs = g.sent.length() <= g.rows.length() and
    g.sent.indices().forall(i => g.sent[i].with("raw", false) == g.rows[i].with("raw", false))
  val inv_step_export_clean = g.sent.indices().forall(i => not(g.sent[i].raw))
  val inv_reward_identity = (r.fault == "reward" or r.reward == r.earned)
    and (not(trained) or allowed(r.verdict, r.improving).contains(r.reward))
  val inv_dirty_identifier_refused = not(r.dirty) or r.phase == "refused"
  val inv_address_matches_content = not(trained or r.phase == "stored") or r.address == "content"
  val inv_no_laundered_address = not(trained or r.phase == "stored") or r.fault != "address"
  val inv_record_clean = not(trained or r.phase == "stored" or r.phase == "exported") or (r.scrubbed and not(r.raw))
  val inv_admitted_once = not(trained) or r.fault != "duplicate"
  val inv_split_isolated = not(trained) or not(r.held or r.leak)
  val inv_receipt_bound = not(trained) or (r.receipt != "none" and (not(r.ledger) or r.receipt == "match"))
  val inv_training_authorized = r.phase != "prepared" or r.audit == "good" or (r.audit == "none" and r.override)
  val inv_training_has_signal = r.phase != "prepared" or r.group == "informative"

  val refReissued = g.owner.length() > 2
  val refKeptAcrossSnapshots = g.snaps > 1 and g.rows.indices().exists(i => g.rows[i].ref > 0)
  val pixelStep = g.rows.indices().exists(i => g.rows[i].source == "pixel_fallback")
  val staleRefPending = g.route == "a11y_ref" and holder(g.ref) == "gone"
  val stepDenied = g.denied
  val twoStepsExported = g.sent.length() == 2 and g.rows[0] != g.rows[1]
  val stepsFromTwoObservations = g.rows.length() == 2 and g.rows[0].obs != g.rows[1].obs
  val rawReaddressed = r.phase == "stored" and r.fault == "unscrubbed"
  val redactedRowRefused = r.phase == "refused" and r.fault == "unscrubbed" and r.position == 2 and r.scrubbed
  val forgedRewardRefused = r.phase == "refused" and r.position == 5
  val foreignReceiptRefused = r.phase == "refused" and r.position == 6
  val leakRefused = r.phase == "refused" and r.position == 8
  val improvingPrepared = r.phase == "prepared" and r.reward == "improving"
  val preparedFromLedger = r.phase == "prepared" and r.ledger
  val failedAuditRefused = r.phase == "refused" and r.audit == "bad" and r.override

  // Count live elements instead of continuing the serial: a departed ref comes back.
  // Only without a pending target, so that the ref itself is the first bad thing.
  action buggyRecycleStep = if (recording and g.snaps == 1 and g.a == 1 and g.b == 0 and g.route == "none")
    all { g' = { ...g, snaps: 2, a: 0, b: 1 }, r' = r } else step
  action buggyStaleRefStep = if (staleRefPending and g.rows.length() < 2 and recording)
    all { record(false, true, true), r' = r } else step
  // Let pixels settle an ambiguous query.
  action buggyPixelStep = if (g.route == "ungrounded" and g.hits == 2)
    all { g' = g.with("route", "pixel_fallback"), r' = r } else step
  action buggySourceStep = if (g.route != "none" and g.rows.length() < 2 and recording)
    all { record(true, false, true), r' = r } else step
  // Pair the action with whichever observation the recorder names.
  action buggyObservationStep = if (g.route != "none" and g.rows.length() < 2 and recording)
    all { record(true, true, false), r' = r } else step
  action buggySwapStep = if (g.rows.length() == 2 and recording)
    all { g' = { ...g, sent: List({ ...g.rows[1], raw: false }) }, r' = r } else step
  action buggyRawStep = if (g.rows.length() > g.sent.length())
    all { g' = { ...g, sent: g.sent.append(g.rows[g.sent.length()]) }, r' = r } else step
  action skipCheck = all { r' = r.with("position", r.position + 1), g' = g }
  def at(position: int): bool = r.phase == "checking" and r.position == position
  action buggyRewardStep = if (at(5)) skipCheck else step
  action buggyIdentifierStep = if (r.phase == "refused" and r.dirty and r.earned != "invalid")
    all { r' = r.with("phase", "built"), g' = g } else step
  // Store the redacted bytes under the address of the raw ones.
  action buggyAddressStep = if (r.phase == "built" and r.fault == "unscrubbed")
    all { r' = { ...r, raw: false, scrubbed: true, address: "stale", phase: "stored" }, g' = g } else step
  // Give any record a fresh address, also one that never matched its own.
  action buggyLaunderStep = if (r.phase == "built" and r.address == "stale")
    all { r' = { ...r, address: "content", phase: "stored" }, g' = g } else step
  action buggyScrubStep = if (r.phase == "built" and r.raw)
    all { r' = r.with("phase", "exported"), g' = g } else step
  action buggyDuplicateStep = if (at(3)) skipCheck else step
  action buggySplitStep = if (at(4)) skipCheck else step
  action buggyLeakStep = if (at(8)) skipCheck else step
  action buggyReceiptStep = if (at(6)) skipCheck else step
  action buggyAuditStep = if (r.phase == "admitted")
    all { r' = { ...r, audit: "bad", override: true, group: "informative", phase: "prepared" }, g' = g } else step
  action buggySignalStep = if (r.phase == "admitted")
    all { r' = { ...r, audit: "good", group: "zero_variance", phase: "prepared" }, g' = g } else step
}
