// covered_files: src/swarmlab/core/harness_turns.py, src/swarmlab/harness/arena.py, src/swarmlab/harness/loop.py
// last_checked_digest: d6f41fee37adc2216834ad1fefb6da38f26c595d0efdaa506971312a5a7b3b0c
// Two sequential participants, two slots each, one graft. Ranks 1 and 2
// identify distinct improving attempts. An invalid PASS still ends repair.
// Inputs are settled outcomes, not background callbacks or ledger commits.
module harness_turns {
  type State = {mode: str, roundNo: int, i: int, used: int, a: bool, b: bool,
    solvedA: bool, solvedB: bool, best: int, parent: int}
  type Edge = {event: str, ok: bool, post: State}
  pure val empty = {mode:"", roundNo:1, i:0, used:0, a:false,b:false,
    solvedA:false,solvedB:false,best:0,parent:0}
  var s: State
  var before: State
  var op: str
  var accepted: bool
  action init = all {s'=empty,before'=empty,op'="",accepted'=false}
  pure val modes = Set("arena","alias","unsolved")
  pure val inputs = Set("fail","verification","proposal","low","high","invalid")
  pure def events(x: State): Set[str] = if (x.mode=="") modes else inputs
  pure def rank(e: str): int = if (e=="low") 1 else if (e=="high") 2 else 0
  pure def pass(e: str): bool = rank(e)>0 or e=="invalid"
  pure def retry(e: str): bool = e=="fail" or e=="verification"
  pure def advance(x: State,e: str,bug: str): State = {
    val timeout = e=="proposal" and bug!="forget"
    val shared = x.mode=="alias" and bug!="split"
    val a = x.a or (timeout and (shared or x.i==0))
    val b = x.b or (timeout and (shared or x.i==1))
    val solved = x.mode=="unsolved" and pass(e) and bug!="repeatSolved"
    val sa = x.solvedA or (solved and x.i==0)
    val sb = x.solvedB or (solved and x.i==1)
    val skipA = a or sa
    val skipB = b or sb
    val wrap = x.i==1 or skipB or (bug=="skipSecond" and not(skipA))
    val exhausted = skipA and skipB
    val best = if (rank(e)>x.best or (bug=="regress" and e=="low")) rank(e) else x.best
    {mode:x.mode,roundNo:if (exhausted) 3 else if (wrap) x.roundNo+1 else x.roundNo,
      i:if (exhausted or (wrap and not(skipA))) 0 else 1, used:0,a:a,b:b,solvedA:sa,solvedB:sb,
      best:best,parent:if ((wrap and not(exhausted)) or (bug=="move" and x.roundNo==2)) best else x.parent}
  }
  pure def edge(x: State,e: str,bug: str): Edge = {
    if (x.mode=="") {event:e,ok:true,post:{...x,mode:e}}
    else if (x.roundNo>2 and bug=="lateRetry" and retry(e) and x.used==0)
      {event:e,ok:true,post:{...x,used:1}}
    else if (x.roundNo>2) {event:e,ok:false,post:x}
    else if (retry(e) and (x.used==0 or bug=="extra")) {event:e,ok:true,post:{...x,used:x.used+1}}
    else {event:e,ok:true,post:advance(x,e,bug)}
  }
  pure def relation(x: State,bug: str): Set[Edge] = events(x).map(e=>edge(x,e,bug))
  action protocol(bug: str): bool = {
    nondet e = events(s).oneOf()
    val r = edge(s,e,bug)
    all {before'=s,op'=e,accepted'=r.ok,s'=r.post}
  }
  action step = protocol("")
  action extra = protocol("extra")
  action forget = protocol("forget")
  action split = protocol("split")
  action repeatSolved = protocol("repeatSolved")
  action regress = protocol("regress")
  action move = protocol("move")
  action skipSecond = protocol("skipSecond")
  action lateRetry = protocol("lateRetry")
  val turn = accepted and inputs.contains(op)
  val same = before.i==s.i and before.roundNo==s.roundNo
  val inv_slots = s.used>=0 and s.used<2 and s.roundNo<=3 and
    (turn implies (if (retry(op) and before.used==0) same and s.used==1 else not(same) and s.used==0))
  val inv_quarantine = (before.a implies s.a) and (before.b implies s.b) and
    ((turn and op=="proposal") implies (if (before.i==0) s.a else s.b)) and
    (s.roundNo<=2 implies not(if (s.i==0) s.a else s.b))
  val inv_alias = s.mode=="alias" implies s.a==s.b
  val inv_solved = (s.roundNo<=2 implies not(if (s.i==0) s.solvedA else s.solvedB)) and
    ((turn and pass(op) and before.mode=="unsolved") implies (if (before.i==0) s.solvedA else s.solvedB))
  val inv_promotion = turn implies (s.best>=before.best and s.best>=rank(op) and
    (s.best==before.best or s.best==rank(op)))
  val inv_parent = s.roundNo<=2 implies (if (s.roundNo==before.roundNo) s.parent==before.parent else s.parent==s.best)
  // Every settled episode hands off to the next eligible participant, or
  // back to the first eligible participant at the next round boundary.
  val eligibleA = not(s.a or s.solvedA)
  val eligibleB = not(s.b or s.solvedB)
  val inv_cursor = (turn and not(same)) implies (
    if (before.i==0 and eligibleB) s.i==1 and s.roundNo==before.roundNo
    else if (eligibleA or eligibleB) s.roundNo==before.roundNo+1 and s.i==(if (eligibleA) 0 else 1)
    else s.roundNo==3)
  val inv_terminal = before.roundNo>2 implies (not(accepted) and before==s)
  val repaired = turn and before.used==1 and rank(op)>before.best
  val capped = turn and before.used==1 and retry(op)
  val pinned = s.roundNo==2 and s.i==1 and s.best>s.parent
  val sharedTimeout = turn and s.mode=="alias" and op=="proposal"
  val skipped = s.roundNo==2 and s.i==1 and s.solvedA
  val timedOut = turn and op=="verification" and s.used==1
}
