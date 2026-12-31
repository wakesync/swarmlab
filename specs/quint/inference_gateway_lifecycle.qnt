// covered_files: src/swarmlab/core/inference_gateway.py, src/swarmlab/cluster/inference_gateway.py, src/swarmlab/cluster/turn_router.py
// last_checked_digest: c8cd1bda959e1aed7a5557de325a865f2714baa8a38947de3e8ef28bb1692f95
// Schedule slices, not a product of all possible histories. One handler plus a
// second connection/claim/reservation. Budget 3, prompt 1, explicit cap 1.
// Retry uses the same uncapped request (default reserve 2 clipped to remaining).
// Listener limit 1; other slices start with a granted permit and allow a rival.
// A rival's admission and dispatch are contracted; its settlement is separate.
// At most one revision change per schedule. Runtime tests, not this model,
// check that revisions do not repeat across resets, handoffs and token rotation.
// Even generations are ready, odd ones are not. "retire" removes the backend
// and "readd" registers the same name again, not ready, without reusing a leased
// generation. "lapsed" is a ghost: a fence happened since the current lease.
// The recycle fault contracts a forgotten history with the later promotion.
// The choice among several backends (rendezvous hashing) is tested, not modeled.
// Host reset retires the ledger, not the pending claim or the backend lease.
module inference_gateway_lifecycle {
  type Server = { lane:str, phase:str, active:int, stopped:bool, revision:str,
    generation:int, lease:int, member:bool, lapsed:bool, held:int, rival:int, used:int, receipts:int,
    calls:int, cache:str, reply:str, status:int }
  type Result = {accepted:bool, post:Server}
  var s: Server
  pure val empty = {lane:"start", phase:"idle", active:0, stopped:false, revision:"same",
    generation:0, lease:0, member:true, lapsed:false, held:0, rival:0, used:0, receipts:0, calls:0,
    cache:"empty", reply:"", status:0}
  action init = s' = empty
  pure def events(x:Server): Set[str] = {
    val lane = x.lane
    val p = x.phase
    if (lane == "start") Set("listener","auth","budget","reset","backend","retry","stop")
    else if (lane == "listener") Set("accept","stop","release","spawnFail")
    else if (p == "auth") Set("claim","unauthorized")
    else if (p == "claimed") Set("lease","unavailable")
    else if (p == "leased") {
      if (lane == "auth") Set("reserve","reset","rotate","bind","expire") else Set("reserve")
    }
    else if (p == "held" and lane == "budget") Set("send","duplicate","conflict","rival","small")
    else if (p == "held" and lane == "backend") Set("send","preempt","ready","retire","readd")
    else if (p == "held") Set("send")
    else if (p == "sent" and lane == "reset") Set("ok","reset","fresh")
    else if (p == "sent" and lane == "backend") Set("ok","preempt","ready","retire","readd")
    else if (p == "sent" and lane == "retry" and x.calls == 1) Set("ok","lost","large","partial","throw")
    else if (p == "sent" and lane == "stop") Set("ok","stop")
    else if (p == "sent" and lane == "budget") Set("ok","over")
    else if (p == "sent") Set("ok")
    else if (p == "charged" and lane == "backend") Set("finish","preempt","ready","retire","readd")
    else if (p == "charged") Set("finish")
    else if (p == "finished" and lane == "retry") Set("cleanup","duplicate")
    else if (p == "finished") Set("cleanup")
    else if (p == "deliver" and lane == "retry") Set("deliver","disconnect")
    else if (p == "deliver") Set("deliver")
    else if (p == "closed" and x.calls == 1 and lane == "retry") Set("retry","evict","forget")
    else if (p == "closed" and lane == "budget" and x.used > 3) Set("retry","other")
    else if (p == "closed" and x.calls == 1 and lane == "backend") Set("retry","retire")
    else if (p == "closed" and x.calls == 1 and lane == "budget") Set("retry")
    else if (x.rival > 0) Set("releaseRival") else Set("idle")
  }
  pure def yes(y:Server): Result = {accepted:true, post:y}
  pure def outcome(x:Server, e:str, bug:str): Result = {
    val no = {accepted:false, post:x}
    val current = x.generation == x.lease
    val retained = x.cache == "hit"
    val changed = x.revision != "same"
    val room = 3 - x.used - x.held
    if (x.lane == "start") yes({...empty, lane:e,
      phase:if (e == "listener") "idle" else "auth", active:if (e == "listener") 0 else 1})
    else if (e == "stop") yes({...x, stopped:true, status:if (x.lane == "listener") x.active else x.status})
    else if (e == "accept" and not(x.stopped) and (x.active < 1 or bug == "overflow"))
      yes(x.with("active", x.active + 1))
    else if (Set("release","spawnFail").contains(e) and x.active > 0) yes({...x, active:0, status:0})
    else if (e == "releaseRival") yes({...x, rival:0, held:x.held-x.rival, used:x.used+1, receipts:x.receipts+1})
    else if (e == "unauthorized" or e == "unavailable")
      yes({...x, phase:"done", active:0, status:if (e == "unauthorized") 401 else 503})
    else if (e == "claim") yes(x.with("phase","claimed"))
    else if (e == "lease") yes({...x, phase:"leased", lease:x.generation, lapsed:false})
    else if (Set("reset","bind","rotate").contains(e) and not(changed))
      yes({...x, revision:e, held:0, used:0})
    else if (e == "fresh" and x.revision == "reset" and x.rival == 0)
      yes({...x, held:1, rival:1})
    else if (e == "expire" or e == "reserve" or e == "other") {
      val amount = if (x.lane == "retry" and room == 1) 1 else 2
      val code = if (changed and bug != "stale") { if (x.revision == "rotate") 401 else 409 }
        else if (e == "expire") 504 else if (room < amount) 429 else 0
      if (code > 0) yes({...x, phase:"done", active:0, status:code})
      else yes({...x, phase:"held", held:x.held+amount})
    }
    else if (Set("retry","duplicate","conflict").contains(e)) {
      val code = if (e == "conflict") 409 else if (x.cache == "tomb") 410
        else if (retained and bug != "redispatch") 200 else if (e != "retry") 425
        else if (x.generation == 1) 503 else 0
      if (code == 0) yes({...x, phase:"leased", active:1, lease:x.generation, lapsed:false, reply:"", status:0})
      else yes({...x, phase:if (e == "retry") "done" else x.phase, status:code})
    }
    else if (Set("rival","small").contains(e) and x.rival == 0) {
      val need = if (e == "small") 1 else 2
      if (need > room and bug != "ignoreHeld") yes(x.with("status",429))
      else yes({...x, held:x.held+need, rival:need, status:0})
    }
    else if (e == "preempt" and x.generation == 0) yes({...x, generation:1, lapsed:true})
    else if (e == "ready" and x.generation == 1 and x.member) yes(x.with("generation",2))
    else if (e == "retire" and x.member and x.generation < 2)
      yes({...x, generation:1, member:false, lapsed:true})
    else if (e == "readd" and not(x.member))
      yes({...x, member:true, generation:if (bug == "recycle") 0 else x.generation})
    else if (e == "send" and current) yes({...x, phase:"sent", calls:x.calls+1})
    // A fenced pre-send or an exception charges the prompt; a lost upstream
    // reply charges prompt plus the estimate for a synthetic error body.
    else if (Set("send","ok","lost","over","partial","large","throw").contains(e)) {
      val cost = if (e == "lost") 2 else if (e == "over") 4 else 1
      val oldEpoch = x.revision == "reset"
      val billed = if (oldEpoch and bug != "late") 0 else cost
      yes({...x, phase:"charged", reply:e, used:x.used+billed,
        held:if (oldEpoch) x.held else x.rival,
        receipts:x.receipts+(if (oldEpoch) 0 else cost)})
    }
    else if (e == "finish") {
      val eligible = Set("ok","over").contains(x.reply)
      val cache = if (eligible and (current or bug == "obsolete")) "hit"
        else if (current and x.reply == "large") "tomb" else "empty"
      yes({...x, phase:"finished", cache:cache})
    }
    else if (e == "cleanup") yes(x.with("phase","deliver"))
    else if (e == "deliver" or e == "disconnect")
      yes({...x, phase:"closed", active:0, status:if (e == "disconnect" or x.reply == "throw") 0
        else if (retained) 200 else if (current) 502 else 503})
    else if (e == "evict" and retained) yes(x.with("cache","tomb"))
    else if (e == "forget" and x.cache == "tomb") yes(x.with("cache","empty"))
    else no
  }
  pure def relation(x:Server, bug:str): Set[{event:str, result:Result}] =
    events(x).map(e => {event:e, result:outcome(x,e,bug)})
  action protocol(bug:str): bool = {
    nondet e = events(s).oneOf()
    s' = outcome(s,e,bug).post
  }
  action step = protocol("none")
  val inv_permit = s.active >= 0 and s.active <= 1 and
    (s.lane != "listener" or not(s.stopped) or s.active <= s.status)
  val inv_auth = s.lane != "auth" or s.revision == "same" or
    (s.held == 0 and s.calls == 0 and s.used == 0)
  val inv_budget = s.held >= 0 and s.held <= 3 and s.held == s.rival +
    (if (Set("held","sent").contains(s.phase) and not(s.lane == "reset" and s.revision == "reset"))
      { if (s.lane == "retry" and s.used == 2) 1 else 2 } else 0)
  val inv_charge = s.used == s.receipts
  val inv_replay = s.cache == "empty" or not(Set("leased","held","sent").contains(s.phase))
  val inv_publish = s.phase != "finished" or s.cache != "hit" or
    (s.lease == s.generation and Set("ok","over").contains(s.reply))
  val inv_retire = not(s.lapsed) or s.lease != s.generation
  val full = s.lane == "listener" and s.stopped and s.active == 1
  val lateFinish = s.stopped and s.phase == "closed" and s.used > 0
  val pending = s.status == 425
  val replayed = s.phase == "done" and s.status == 200 and s.calls == 1
  val refused = s.lane == "auth" and s.revision != "same" and s.phase == "done"
  val retired = s.lane == "reset" and s.rival == 1 and s.phase == "charged"
  val overshoot = s.used > 3 and s.phase == "done" and s.status == 429
  val fenced = s.generation == 2 and s.lease == 0 and s.phase == "finished" and s.calls == 1
  val billedTwice = s.calls == 2 and s.used == 3 and s.reply == "ok"
  val removed = not(s.member) and s.phase == "finished" and s.calls == 1
  val outlived = not(s.member) and s.phase == "done" and s.status == 200
  action overflow = protocol("overflow")
  action stale = protocol("stale")
  action ignoreHeld = protocol("ignoreHeld")
  action late = protocol("late")
  action redispatch = protocol("redispatch")
  action obsolete = protocol("obsolete")
  action recycle = protocol("recycle")
}
