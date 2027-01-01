// covered_files: src/swarmlab/core/gpu_slots.py, src/swarmlab/sandbox/gpu_slot_pool.py, tests/test_itf_gpu_slot_pool.py
// last_checked_digest: fe6a44e83a8e02fc4d1ea445520e16a9e6500252cc6e12ed09b5c93f462d7e6c
// Two ordered GPUs A (4 MiB), B (8 MiB). A and B may be leased
// independently or together. Quarantine can overlap a live lease.
// Release inputs name authenticated groups; stale/forged objects are
// rejected by the shell before reduction. X is outside the inventory.
module gpu_slot_pool_lifecycle {
  type State = {a: bool, b: bool, pair: bool, qa: str, qb: str}
  type Edge = {event: str, ok: bool, post: State}
  pure val empty = {a:false, b:false, pair:false, qa:"", qb:""}
  pure val reserves = Set("one", "large", "two", "twoLarge", "oversize")
  pure val releases = Set("cleanA", "cleanB", "cleanPair", "dirtyA", "dirtyB", "dirtyPair")
  pure val marks = Set("markA", "markB", "markX")
  pure val clears = Set("clearA", "clearB", "clearX")
  pure val inputs = reserves.union(releases).union(marks).union(clears)
  var s: State
  var before: State
  var op: str
  var accepted: bool
  action init = all {s'=empty, before'=empty, op'="", accepted'=false}

  pure def edge(x: State, e: str, bug: str): Edge = {
    val freeA = not(x.a) and (x.qa=="" or bug=="reuseDirty")
    val freeB = not(x.b) and x.qb==""
    val deny = {event:e, ok:false, post:x}
    val dirty = Set("dirtyA", "dirtyB", "dirtyPair").contains(e) and bug!="forgetDirty"
    val qa = if (dirty) "fault" else x.qa
    val qb = if (dirty) "fault" else x.qb
    if (e=="one" and freeA)
      {event:e, ok:true, post:{...x, a:true}}
    else if ((e=="one" or e=="large") and freeB)
      {event:e, ok:true, post:{...x, b:true}}
    else if (e=="two" and freeA and freeB)
      {event:e, ok:true, post:{...x, a:true, b:true, pair:true}}
    else if (e=="two" and freeA and bug=="partial")
      {event:e, ok:false, post:{...x, a:true}}
    else if (Set("cleanA", "dirtyA").contains(e) and x.a and (not(x.pair) or bug=="splitLease"))
      {event:e, ok:true, post:{...x, a:false, pair:false, qa:qa}}
    else if (Set("cleanB", "dirtyB").contains(e) and x.b and not(x.pair))
      {event:e, ok:true, post:{...x, b:false, qb:qb}}
    else if (Set("cleanPair", "dirtyPair").contains(e) and x.pair)
      {event:e, ok:true, post:{...x, a:false, b:false, pair:false, qa:qa, qb:qb}}
    else if (e=="markA" and not(x.a and bug=="skipActive"))
      {event:e, ok:true, post:{...x, qa:"manual"}}
    else if (e=="markB") {event:e, ok:true, post:{...x, qb:"manual"}}
    else if (e=="clearA" and (not(x.a) or bug=="clearLive"))
      {event:e, ok:true, post:{...x, qa:""}}
    else if (e=="clearB" and not(x.b)) {event:e, ok:true, post:{...x, qb:""}}
    else deny
  }
  pure def relation(x: State, bug: str): Set[Edge] = inputs.map(e=>edge(x,e,bug))
  action protocol(bug: str): bool = {
    nondet e = inputs.oneOf()
    val r = edge(s,e,bug)
    all {before'=s, op'=e, accepted'=r.ok, s'=r.post}
  }
  action step = protocol("")
  action reuseDirty = protocol("reuseDirty")
  action partial = protocol("partial")
  action splitLease = protocol("splitLease")
  action forgetDirty = protocol("forgetDirty")
  action skipActive = protocol("skipActive")
  action clearLive = protocol("clearLive")

  val availableA = not(before.a) and before.qa==""
  val availableB = not(before.b) and before.qb==""
  val inv_reserve = reserves.contains(op) implies all {
    accepted == ((op=="one" and (availableA or availableB)) or
      (op=="large" and availableB) or (op=="two" and availableA and availableB)),
    accepted implies all {
      s.a == (before.a or op=="two" or (op=="one" and availableA)),
      s.b == (before.b or op!="one" or not(availableA)),
      s.pair == (op=="two"), s.qa==before.qa, s.qb==before.qb
    }
  }
  val inv_refusal = not(accepted) implies s==before
  val dropA = Set("cleanA", "dirtyA", "cleanPair", "dirtyPair").contains(op)
  val dropB = Set("cleanB", "dirtyB", "cleanPair", "dirtyPair").contains(op)
  val inv_release = releases.contains(op) implies all {
    accepted == (before.pair==(dropA and dropB) and (dropA implies before.a) and (dropB implies before.b)),
    accepted implies (not(s.pair) and s.a==(before.a and not(dropA)) and s.b==(before.b and not(dropB)))
  }
  val unclean = Set("dirtyA", "dirtyB", "dirtyPair").contains(op)
  val inv_teardown = (accepted and releases.contains(op)) implies all {
    s.qa == (if (unclean and dropA) "fault" else before.qa),
    s.qb == (if (unclean and dropB) "fault" else before.qb)
  }
  val inv_quarantine = marks.contains(op) implies all {
    accepted == (op!="markX"),
    accepted implies (s == (if (op=="markA") {...before, qa:"manual"} else {...before, qb:"manual"}))
  }
  val inv_clear = clears.contains(op) implies all {
    accepted == ((op=="clearA" and not(before.a)) or (op=="clearB" and not(before.b))),
    accepted implies (s == (if (op=="clearA") {...before, qa:""} else {...before, qb:""}))
  }
  val paired = s.pair
  val independent = s.a and s.b and not(s.pair)
  val filtered = accepted and op=="large" and availableA
  val exhausted = not(accepted) and op=="two" and availableA and not(availableB)
  val splitDenied = before.pair and op=="cleanA" and not(accepted)
  val dirtyPairReleased = accepted and op=="dirtyPair"
  val markedLive = accepted and op=="markA" and before.a
  val clearDenied = not(accepted) and op=="clearA" and before.a and before.qa!=""
  val restored = accepted and op=="clearB" and before.qb!=""
}
