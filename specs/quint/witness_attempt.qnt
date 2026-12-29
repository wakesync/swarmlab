// covered_files: src/swarmlab/core/sandbox_witness.py, src/swarmlab/sandbox/witness.py
// last_checked_digest: 75488082f03d0513e04270cbc92b82de4dceb9fb08aba3456f2b91c75d6343ea
// One in-process verify_attempt. Git, scanners, hashing and the verifier are observations.
// Token "a" is the patch of the attempt, "b" any other bytes. Up to two hostile mutants.
module witness_attempt {
  type Attempt = { patch: str, phase: str, applied: str, mutants: int, held: int, passed: int,
    strong: bool, primary: str, mutant: str, refused: bool, cause: str, verdict: str, evidence: str }
  type Event = { op: str, v: str }
  var s: Attempt
  pure val empty = { patch: "a", phase: "start", applied: "", mutants: 0, held: 0, passed: 0,
    strong: false, primary: "", mutant: "", refused: false, cause: "", verdict: "", evidence: "untested" }
  action init = s' = empty
  pure val runs = Set("zero", "nonzero", "cut", "killed", "timeout")
  pure val mutantRuns = Set("proven", "accepted", "inconclusive", "cut", "killed", "timeout")
  pure def plain(ops: Set[str]): Set[Event] = ops.map(o => { op: o, v: "" })
  pure def ran(ops: Set[str]): Set[Event] =
    ops.map(o => Set({ op: o, v: "strong" }, { op: o, v: "weak" })).flatten()
  // The complete event domain, offered in every state.
  pure val events = Set("0", "1", "2").map(n => { op: "begin", v: n })
    .union(Set("a", "b").map(p => { op: "ok", v: p }))
    .union(plain(Set("ok", "scan", "hostile", "policy", "raised")))
    .union(ran(runs.union(Set("falseAccept")).union(mutantRuns)))
  pure def expected(x: Attempt): Set[Event] =
    if (x.phase == "start") events.filter(e => e.op == "begin")
    else if (x.phase == "static") plain(Set("ok", "scan", "hostile", "policy"))
    else if (x.phase == "bind") plain(Set("ok", "raised"))
    else if (x.phase == "apply") plain(Set("scan", "hostile", "policy", "raised"))
      .union(Set("a", "b").map(p => { op: "ok", v: p }))
    else if (x.phase == "primary") ran(runs.union(Set("falseAccept"))).union(plain(Set("raised")))
    else if (x.phase == "mutant") ran(mutantRuns).union(plain(Set("raised")))
    else if (x.phase == "judge")
      plain(if (x.primary == "zero") Set("ok", "policy", "raised") else Set("ok", "raised"))
    else Set()
  pure def failed(x: Attempt, why: str, verdict: str): Attempt =
    { ...x, phase: "done", cause: why, verdict: verdict }
  pure def challenge(x: Attempt, e: Event, bug: str): Attempt = {
    val seen = if (x.strong and e.v == "weak") "weaker" else e.op
    val holds = seen == "proven" or (seen == "cut" and bug == "countCut")
      or (seen == "inconclusive" and bug == "countInconclusive")
    val held = if (holds) x.held + 1 else x.held
    { ...x, mutant: seen, refused: not(holds), held: held,
      phase: if (holds and held < x.mutants) "mutant" else "judge" }
  }
  pure def judge(x: Attempt, bug: str): Attempt = {
    val refused = x.refused and bug != "ignoreRefusal"
    val refusal = if (x.mutant == "accepted" or bug == "blameCheckerFailure")
      "rejected_vacuous" else "error"
    val verdict = if (x.primary == "zero") (if (refused) refusal else "pass")
      else if (x.primary == "timeout") "timeout"
      else if (x.primary == "falseAccept") "rejected_vacuous" else "fail"
    val inflated = (x.mutants == 0 and bug == "unchallenged")
      or (x.held > 0 and x.held == x.mutants and bug == "unsignedOracle")
    { ...x, phase: "done", passed: x.passed + 16, cause: "ok", verdict: verdict,
      evidence: if (verdict != "pass") "untested" else if (x.strong and inflated) "oracle" else "limited" }
  }
  pure def perform(x: Attempt, e: Event, bug: str): Attempt =
    if (e.op == "begin") { ...x, phase: "static",
      mutants: if (e.v == "0") 0 else if (e.v == "1") 1 else 2 }
    else if (e.op == "raised") failed(x, e.op, "error")
    else if (e.op == "scan") failed(x, e.op, if (bug == "scanHostile") "rejected_hostile" else "error")
    else if (e.op == "hostile") failed(x, e.op, "rejected_hostile")
    else if (e.op == "policy") failed(x, e.op, "rejected_vacuous")
    else if (x.phase == "static") { ...x, passed: 1, phase: if (bug == "skipBind") "apply" else "bind" }
    else if (x.phase == "bind") { ...x, passed: x.passed + 2, phase: "apply" }
    else if (x.phase == "apply") (if (e.v == x.patch or bug == "otherPatch")
      { ...x, passed: x.passed + 4, applied: e.v, phase: "primary" }
      else failed({ ...x, applied: e.v }, "mismatch", "error"))
    else if (x.phase == "primary") { ...x, passed: x.passed + 8, primary: e.op, strong: e.v == "strong",
      phase: if (e.op == "zero" and x.mutants > 0 and bug != "skipMutants") "mutant" else "judge" }
    else if (x.phase == "mutant") challenge(x, e, bug)
    else judge(x, bug)
  pure def outcome(x: Attempt, e: Event, bug: str): { accepted: bool, post: Attempt } =
    if (expected(x).contains(e)) { accepted: true, post: perform(x, e, bug) }
    else { accepted: false, post: x }
  pure def relation(x: Attempt, bug: str): Set[{ event: Event, result: { accepted: bool, post: Attempt } }] =
    events.map(e => { event: e, result: outcome(x, e, bug) })
  // Prefer the successful event, or few samples would reach the last stage.
  pure def success(x: Attempt): Event =
    if (x.phase == "apply") { op: "ok", v: x.patch }
    else if (x.phase == "primary") { op: "zero", v: "strong" }
    else if (x.phase == "mutant") { op: "proven", v: "strong" }
    else { op: "ok", v: "" }
  action protocol(bug: str): bool = {
    nondet e = events.oneOf()
    nondet n = Set("0", "1", "2").oneOf()
    any {
      s' = outcome(s, e, bug).post,
      s' = outcome(s, if (s.phase == "start") { op: "begin", v: n } else success(s), bug).post
    }
  }
  action step = protocol("none")

  // A step runs only after exactly the steps before it.
  val inv_order = and {
    s.phase == "static" implies s.passed == 0,
    s.phase == "bind" implies s.passed == 1,
    s.phase == "apply" implies s.passed == 3,
    s.phase == "primary" implies s.passed == 7,
    s.phase == "mutant" implies (s.passed == 15 and s.primary == "zero"),
    s.phase == "judge" implies s.passed == 15,
    s.cause == "ok" implies s.passed == 31
  }
  val inv_verdict = and {
    (s.phase == "done") == (s.verdict != ""),
    Set("scan", "raised", "mismatch").contains(s.cause) implies s.verdict == "error",
    s.cause == "hostile" implies s.verdict == "rejected_hostile",
    s.cause == "policy" implies s.verdict == "rejected_vacuous",
    s.cause == "ok" implies and {
      (s.verdict == "timeout") == (s.primary == "timeout"),
      (s.verdict == "fail") == Set("nonzero", "cut", "killed").contains(s.primary),
      s.primary == "falseAccept" implies s.verdict == "rejected_vacuous",
      (s.primary == "zero" and s.verdict != "pass") implies
        (s.refused and s.verdict == (if (s.mutant == "accepted") "rejected_vacuous" else "error"))
    }
  }
  // Whatever ran, ran on the patch that the receipt names.
  val inv_patch_bound = (s.primary != "" or s.phase == "primary") implies s.applied == s.patch
  val inv_pass_complete = s.verdict == "pass" implies
    (s.primary == "zero" and not(s.refused) and s.held == s.mutants)
  val inv_mutant_conclusive = s.refused == not(Set("", "proven").contains(s.mutant))
  val inv_evidence = s.evidence == (if (s.verdict == "pass") "limited" else "untested")

  val strongProvenLimited = s.strong and s.held == 2 and s.verdict == "pass" and s.evidence == "limited"
  val unchallengedPass = s.verdict == "pass" and s.strong and s.mutants == 0
  val weakPass = s.verdict == "pass" and not(s.strong) and s.held > 0
  val mutantAccepted = s.cause == "ok" and s.verdict == "rejected_vacuous" and s.mutant == "accepted"
  val mutantCut = s.cause == "ok" and s.verdict == "error" and s.mutant == "cut"
  val mutantWeaker = s.cause == "ok" and s.verdict == "error" and s.mutant == "weaker"
  val mutantInconclusive = s.cause == "ok" and s.verdict == "error" and s.held == 1 and s.mutant == "inconclusive"
  val mutantRaised = s.cause == "raised" and s.verdict == "error" and s.passed == 15 and not(s.refused) and s.held < s.mutants and s.primary == "zero"
  val primaryCut = s.verdict == "fail" and s.primary == "cut"
  val timedOut = s.verdict == "timeout"
  val falseAccept = s.cause == "ok" and s.primary == "falseAccept"
  val hostile = s.verdict == "rejected_hostile"
  val scanStatic = s.cause == "scan" and s.passed == 0
  val scanApply = s.cause == "scan" and s.passed == 3
  val otherPatchRefused = s.cause == "mismatch"

  action skipBind = protocol("skipBind")
  action scanHostile = protocol("scanHostile")
  action otherPatch = protocol("otherPatch")
  action skipMutants = protocol("skipMutants")
  action ignoreRefusal = protocol("ignoreRefusal")
  action countCut = protocol("countCut")
  action unchallenged = protocol("unchallenged")
  action countInconclusive = protocol("countInconclusive")
  action blameCheckerFailure = protocol("blameCheckerFailure")
  action unsignedOracle = protocol("unsignedOracle")
}
