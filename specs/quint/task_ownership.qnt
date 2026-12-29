// covered_files: src/swarmlab/core/task_ownership.py, src/swarmlab/harness/board.py
// last_checked_digest: 5da5a170dcd34d12ac89d2704b1e149f43ca13dcf8264ddb991390dead79f188
// One target and its one-way prerequisite. A release is administrative.
// Imported YAML may be blocked, done or even claimed without an owner.
module task_ownership {
  type State = {status: str, owner: str, dep: str}
  type Edge = {event: str, ok: bool, post: State}
  pure val empty = {status:"missing", owner:"", dep:"missing"}
  var s: State
  var before: State
  var op: str
  var accepted: bool
  action init = all {s'=empty,before'=empty,op'="",accepted'=false}
  pure val creates = Set("open","blocked","claimed","completed")
  pure val claims = Set("claimA","claimB")
  pure val finishes = Set("finishA","finishB")
  pure val inputs = creates.union(claims).union(finishes).union(Set("release","addDep","finishDep"))
  pure def actor(e: str): str = if (e=="claimA" or e=="finishA") "a" else "b"
  pure def edge(x: State,e: str,bug: str): Edge = {
    val absent = x.status=="missing"
    val ready = x.dep=="done" or bug=="bypass"
    val deny = {event:e,ok:false,post:x}
    if (e=="addDep" and x.dep=="missing") {event:e,ok:true,post:{...x,dep:"open"}}
    else if (e=="finishDep" and x.dep=="open") {event:e,ok:true,post:{...x,dep:"done"}}
    else if (creates.contains(e) and (absent or bug=="overwrite"))
      {event:e,ok:true,post:{...x,status:e,owner:""}}
    else if (absent) deny
    else if (bug=="dirtyDenial" and claims.contains(e) and not(ready) and x.status=="open")
      {event:e,ok:false,post:{...x,owner:actor(e)}}
    else if (claims.contains(e) and ready and (x.status=="open" or (bug=="steal" and x.status=="claimed")))
      {event:e,ok:true,post:{...x,status:"claimed",owner:actor(e)}}
    else if (finishes.contains(e) and ready and (x.status=="open" or
      (x.status=="claimed" and (x.owner==actor(e) or bug=="foreign"))))
      {event:e,ok:true,post:{...x,status:"completed",owner:actor(e)}}
    else if (e=="release" and (x.status!="completed" or bug=="reopen"))
      {event:e,ok:true,post:{...x,status:"open",owner:""}}
    else deny
  }
  pure def relation(x: State,bug: str): Set[Edge] = inputs.map(e=>edge(x,e,bug))
  action protocol(bug: str): bool = {
    nondet e = inputs.oneOf()
    val r = edge(s,e,bug)
    all {before'=s,op'=e,accepted'=r.ok,s'=r.post}
  }
  action step = protocol("")
  action overwrite = protocol("overwrite")
  action steal = protocol("steal")
  action foreign = protocol("foreign")
  action bypass = protocol("bypass")
  action reopen = protocol("reopen")
  action dirtyDenial = protocol("dirtyDenial")
  val inv_create = (accepted and creates.contains(op)) implies
    (before.status=="missing" and s.status==op and s.owner=="")
  val inv_claim = (accepted and claims.contains(op)) implies
    (before.status=="open" and before.owner=="" and s.status=="claimed" and s.owner==actor(op))
  val inv_complete = (accepted and finishes.contains(op)) implies
    (s.status=="completed" and s.owner==actor(op) and (before.status=="open" or
      (before.status=="claimed" and before.owner==s.owner)))
  val inv_dependency = (accepted and (claims.contains(op) or finishes.contains(op))) implies before.dep=="done"
  val inv_release = (accepted and op=="release") implies
    (before.status!="completed" and before.status!="missing" and s.status=="open" and s.owner=="")
  val inv_refusal = not(accepted) implies before==s
  val contention = claims.contains(op) and before.status=="claimed" and before.owner!="" and before.owner!=actor(op) and not(accepted)
  val released = accepted and op=="release" and before.owner!=""
  val direct = accepted and finishes.contains(op) and before.status=="open"
  val waiting = not(accepted) and claims.contains(op) and before.status=="open" and before.dep!="done"
  val terminal = not(accepted) and op=="release" and before.status=="completed"
}
