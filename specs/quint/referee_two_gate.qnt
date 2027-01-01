// covered_files: src/swarmlab/core/referee.py, tests/test_itf_referee.py
// last_checked_digest: ef2def8057fa7aba290573094d883c18758c2f17a86d46bf9845bede660a8a18
// One independent pure call per step. Cross all on/only/advisory flags and
// 11 verdicts with 93 scenarios: edits 2..4 x (empty bench or completed
// two-regression streak at every combination of turns 4..6
// and calls 2..4, or 13 histories at turn 5 and calls 3). Minimums 5/3,
// stall window 3, regression limit 2, stall_min_samples 1, confidence 80.
// Minimize, baseline 8, noise 1/8: compare integers by cross multiplication.
// Advisory pairs use raw 2*m and baseline 16 (relative m/8); unpaired
// baseline ignored. Sorted (turn, m) pairs; negative turn encodes invalid.
// Python-only probes: maximize, other thresholds, stall_min_samples=2,
// unsorted and non-finite samples, absent run baseline, missing/nonpositive
// advisory pairs. No general coverage of other configurations, longer or
// arbitrary histories, stall_min_samples>1, float rounding, parsing, judge
// scheduling, malformed inputs or free-form reason text.
module referee_two_gate {
  pure val histories = [
    [], [(5,10)], [(4,10),(5,10)], [(3,10),(4,10),(5,10)],
    [(3,10),(-4,6),(5,10)], [(3,10),(-4,10)], [(4,10),(6,6)], [(4,10),(6,10)],
    [(1,10),(5,9)], [(1,10),(5,7)], [(1,10),(5,6)], [(1,6),(4,7),(5,8)], [(1,8)], [(1,6)],
    [(3,10),(4,10)]
  ]
  pure val verdicts = ["missing","invalid","continue","stop_plateau","stop_regressed"]
  pure val scenarios = 93
  pure val caseCount = 8 * scenarios * 11
  type Input = {on:bool, only:bool, advisory:bool, turn:int, calls:int, edits:int,
                history:int, verdict:str, confidence:int}
  pure def scenario(i: int): Input = {
    val flags = i % 8
    val j = (i / 8) % scenarios
    val v = i / (8 * scenarios)
    // Empty and completed-streak histories bracket the fixed-counter cases.
    val grid = if (j<27) j else j-66
    {on:flags%2==1, only:(flags/2)%2==1, advisory:flags>=4,
     turn:if (grid>=0) 4+(grid/3)%3 else 5, calls:if (grid>=0) 2+grid/9 else 3,
     edits:2+j%3, history:if (j<27) 0 else if (j>=66) 14 else 1+(j-27)/3,
     verdict:verdicts.nth(if (v<2) v else 2+(v-2)/3),
     confidence:if (v<2) v*81 else 79+(v-2)%3}
  }
  type Stats = {first:int, improved:int, best:int, streak:int}
  pure def scan(x: Input, bug: str): Stats = {
    val start = {first:0, improved:0, best:8, streak:0}
    histories.nth(x.history).foldl(start, (b,p) => {
      val t = p._1
      val m = p._2
      if (t<0 or t>x.turn)
        (if (bug=="resetIgnored") {...b, streak:0} else b)
      else {
        val first = if (b.first==0) t else b.first
        if (8*m < 7*b.best) {first:first, improved:t, best:m, streak:0}
        else {...b, first:first, streak:if (8*m > 9*b.best) b.streak+1 else 0}
      }
    })
  }
  type Result = {since:int, streak:int, best:int, source:str, escalate:bool,
                 proposal:str, gate:str, choice:str, score:int}
  pure def decide(x: Input, bug: str): Result = {
    val b = scan(x,bug)
    val advisoryOnly = x.advisory and x.only
    val clock = not(advisoryOnly) and b.first!=0
    val age = x.turn-b.improved
    val bench = clock and b.improved==0 and x.turn-b.first>=x.edits
    val since = if (bench) x.turn-b.first
      else if (b.improved!=0 and (clock or age<x.edits)) age else x.edits
    val regression = b.streak>=2 and (not(advisoryOnly) or bug=="trustBench")
    val ready = x.on and (bug=="early" or (x.calls>=3 and x.turn>=5))
    val escalate = ready and (regression or since>=3)
    val source = if (not(x.on)) "disabled" else if (x.calls<3) "calls"
      else if (x.turn<5) "turn" else if (regression) "regression"
      else if (since<3) "progress" else if (bench) "bench"
      else if (clock and b.improved!=0) "improvement" else "edit"
    val proposal = if (b.streak>=2 and not(x.advisory)) "stop_regressed" else "stop_plateau"
    val gate = if (not(x.on)) "disabled" else if (not(escalate)) "gate1_pass"
      else if (x.only) "gate1_stop"
      else if (x.verdict=="missing" or x.verdict=="invalid") "gate2_fallback"
      else if (x.verdict!="continue" and (x.confidence>=80 or bug=="uncertain")) "gate2_stop"
      else "gate2_continue"
    val choice = if (gate=="disabled" and bug=="forceDisabled") proposal
      else if (gate=="gate1_stop" and bug!="dropStop") proposal
      else if (gate=="gate2_stop") x.verdict else "continue"
    val score = if (gate=="gate1_stop") 100
      else if (gate=="gate2_stop" or gate=="gate2_continue") x.confidence else 0
    {since:since, streak:b.streak, best:b.best, source:source, escalate:escalate,
     proposal:proposal, gate:gate, choice:choice, score:score}
  }
  var index: int
  var x: Input
  var samples: List[(int,int)]
  var r: Result
  action evaluate(i: int, bug: str): bool = all {
    i>=0, i<caseCount, index'=i, x'=scenario(i),
    samples'=histories.nth(scenario(i).history), r'=decide(scenario(i),bug)
  }
  // Calls share no history. Randomize the starting offset, then walk the
  // whole product cyclically so even a single run can check every step.
  action init = {
    nondet flags = 0.to(7).oneOf()
    nondet j = 0.to(scenarios-1).oneOf()
    nondet v = 0.to(10).oneOf()
    evaluate(flags+8*(j+scenarios*v),"")
  }
  action step = evaluate((index+1)%caseCount,"")
  action uncertain = evaluate(5*8*scenarios+8*13+1,"uncertain")
  action forceDisabled = evaluate(8*13,"forceDisabled")
  action dropStop = evaluate(8*13+3,"dropStop")
  action early = evaluate(8*1+3,"early")
  action trustBench = evaluate(8*30+7,"trustBench")
  action resetIgnored = evaluate(8*36+1,"resetIgnored")

  val stopped = r.choice!="continue"
  val requested = Set("stop_plateau","stop_regressed").contains(x.verdict)
  val inv_two_gate = (x.on and not(x.only)) implies all {
    stopped == (r.escalate and requested and x.confidence>=80),
    stopped implies (r.choice==x.verdict and r.score==x.confidence)
  }
  val inv_disabled = not(x.on) implies (not(stopped) and not(r.escalate))
  val inv_single = (x.on and x.only) implies all {
    stopped==r.escalate, stopped implies (r.choice==r.proposal and r.score==100)
  }
  val inv_minimums = r.escalate implies (x.calls>=3 and x.turn>=5)
  val inv_advisory = (x.advisory and x.only) implies all {
    r.since<=x.edits, r.escalate implies x.edits>=3,
    r.choice!="stop_regressed", r.proposal!="stop_regressed"
  }
  // Independent suffix counts after removing invalid and future readings.
  val inv_streak = r.streak==[0,1,2,3,2,1,1,1,0,0,0,2,0,0,2].nth(x.history)
  val atThreshold = r.gate=="gate2_stop" and r.score==80
  val doubtful = r.gate=="gate2_continue" and requested
  val fallback = r.gate=="gate2_fallback" and x.verdict=="invalid"
  val singleRegression = r.gate=="gate1_stop" and r.choice=="stop_regressed"
  val advisoryPass = x.on and x.only and x.advisory and r.streak>=2 and not(stopped)
  val improved = x.edits>=3 and r.since==0 and r.best<8
  val ignoredMiddle = x.history==4 and r.escalate
}
