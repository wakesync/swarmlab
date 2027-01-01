// covered_files: src/swarmlab/core/portfolio.py, tests/test_itf_portfolio.py
// last_checked_digest: 602d091406a594028f145f03c66f7c4f7ca66006ac6ae368432b3f76f6b09233
// One call of allocate_portfolio: a step picks any input of domain and stores
// it with its plan. Calls share no state, so neither do steps.
// Bounds: hills a and b, workers u and v, at most 2 new slots per hill, at
// most 2 free slots per worker. domain lists four complete products (20406
// rows, 20244 distinct inputs), not one product of all fields.
// Hill h requires hardware x and the tag h. A score is num/den.
// Outside the model: hibernation and with_tracked, input validation, the
// predicates behind a hill or worker state, other tag requirements, input
// order, and reassignment chains over more than one hill. The Python tests
// sample the last three, hibernation and wider inputs without this model.
// inv_proportional is about one call and two hills that share workers and
// tier. It says nothing about three hills: one on other workers can change
// the shares. It says nothing across calls: with room for one slot per call,
// the same hill can get that slot every time.
module portfolio_allocation {
  type Hill = {min: int, max: int, active: int, num: int, den: int, tier: str, state: str}
  type Worker = {hw: str, tags: Set[str], max: int, active: int, bps: int, sat: bool, state: str}
  type Input = {hills: str -> Hill, workers: str -> Worker, f: int, o: int, pack: bool}
  type Cells = (str, str) -> int
  type Plan = {n: Cells, slots: str -> int, total: int, paused: Set[str],
    compute: str -> int, capped: bool}

  pure val H = Set("a", "b")
  pure val W = Set("u", "v")
  pure val none: Cells = tuples(H, W).mapBy(_ => 0)
  pure def other(k: str): str =
    if (k=="a") "b" else if (k=="b") "a" else if (k=="u") "v" else "u"
  pure def least(i: int, j: int): int = if (i < j) i else j
  pure def most(i: int, j: int): int = if (i > j) i else j
  pure def sum(ks: Set[str], f: str => int): int = ks.fold(0, (acc, k) => acc + f(k))

  pure def free(x: Input, w: str): int = x.workers.get(w).max - x.workers.get(w).active
  pure def runs(x: Input, h: str): bool = x.hills.get(h).state == "run"
  pure def fits(x: Input, h: str, w: str): bool = {
    val k = x.workers.get(w)
    k.state=="ok" and k.hw=="x" and k.tags.contains(h)
  }
  pure def minLeft(x: Input, h: str): int = most(0, x.hills.get(h).min - x.hills.get(h).active)
  pure def maxLeft(x: Input, h: str): int = most(0, x.hills.get(h).max - x.hills.get(h).active)
  pure def load(n: Cells, w: str): int = n.get(("a", w)) + n.get(("b", w))
  pure def count(n: Cells, h: str): int = n.get((h, "u")) + n.get((h, "v"))
  pure def weight(x: Input, h: str): int = x.hills.get(h).num * x.hills.get(other(h)).den
  pure def leader(x: Input): str = if (weight(x, "a") >= weight(x, "b")) "a" else "b"

  // The allocator, slot by slot.
  pure def tierUsed(x: Input, n: Cells, t: str): int =
    sum(H.filter(h => x.hills.get(h).tier==t), h => count(n, h))
  pure def tierRoom(x: Input, n: Cells, h: str): int = {
    val t = x.hills.get(h).tier
    val total = x.f + x.o - count(n, "a") - count(n, "b")
    if (t=="any") total else least(total, (if (t=="frontier") x.f else x.o) - tierUsed(x, n, t))
  }
  pure def sinks(x: Input, n: Cells, h: str): Set[str] =
    W.filter(w => fits(x, h, w) and load(n, w) < free(x, w))
  // Full workers of h from which the other hill can move one slot away.
  pure def shifts(x: Input, n: Cells, h: str): Set[str] =
    W.filter(w => fits(x, h, w) and n.get((other(h), w)) > 0
      and sinks(x, n, other(h)).contains(other(w)))
  pure def placeable(x: Input, n: Cells, h: str): bool =
    sinks(x, n, h)!=Set() or shifts(x, n, h)!=Set()
  pure def pressed(k: Worker, used: int): int = most(used*10000, k.bps*k.max)
  pure def vFirst(x: Input, n: Cells, bug: str): bool = {
    val ku = x.workers.get("u")
    val kv = x.workers.get("v")
    val uu = ku.active + load(n, "u")
    val uv = kv.active + load(n, "v")
    val eu = pressed(ku, uu)*kv.max
    val ev = pressed(kv, uv)*ku.max
    if (x.pack or bug=="firstFit") kv.tags.size() < ku.tags.size()
    else if (ku.sat != kv.sat) ku.sat
    else if (eu != ev) ev < eu
    else if (uu*kv.max != uv*ku.max) uv*ku.max < uu*kv.max
    else if (ku.bps != kv.bps) kv.bps < ku.bps
    else if (uu != uv) uv < uu
    else ku.max - uu < kv.max - uv
  }
  pure def plus(n: Cells, h: str, w: str, d: int): Cells = n.setBy((h, w), old => old + d)
  pure def grant(x: Input, n: Cells, h: str, bug: str): Cells = {
    val direct = sinks(x, n, h)
    val moved = shifts(x, n, h)
    if (not(runs(x, h)) or tierRoom(x, n, h) <= 0) n
    else if (direct==W) plus(n, h, if (vFirst(x, n, bug)) "v" else "u", 1)
    else if (direct!=Set()) plus(n, h, if (direct.contains("u")) "u" else "v", 1)
    else if (moved!=Set() and bug!="noShift") {
      val w = if (moved.contains("u")) "u" else "v"
      n.plus(h, w, 1).plus(other(h), w, -1).plus(other(h), other(w), 1)
    }
    else n
  }
  pure def grants(x: Input, n: Cells, h: str, k: int, bug: str): Cells =
    range(0, k).foldl(n, (acc, _) => grant(x, acc, h, bug))
  // One round of proportional filling with largest remainders.
  pure def fill(x: Input, n: Cells, bug: str): Cells = {
    val lead = leader(x)
    val wants = H.filter(h => runs(x, h) and count(n, h) < maxLeft(x, h)
      and tierRoom(x, n, h) > 0 and placeable(x, n, h))
    pure def want(h: str): int = maxLeft(x, h) - count(n, h)
    pure def tierWant(t: str): int = sum(wants.filter(h => x.hills.get(h).tier==t), want)
    val near = W.filter(w => wants.exists(h => fits(x, h, w)))
    val linked = wants.union(H.filter(h => near.exists(w => n.get((h, w)) > 0)))
    val reach = sum(W.filter(w => linked.exists(h => fits(x, h, w))), w => free(x, w) - load(n, w))
    val inference = least(x.f + x.o - count(n, "a") - count(n, "b"),
      least(x.f - tierUsed(x, n, "frontier"), tierWant("frontier"))
      + least(x.o - tierUsed(x, n, "oss"), tierWant("oss")) + tierWant("any"))
    val budget = least(least(inference, reach), sum(wants, want))
    val all_ = sum(wants, h => weight(x, h))
    pure def base(h: str): int = budget*weight(x, h) / all_
    pure def rest(h: str): int = budget*weight(x, h) % all_
    val spare = budget - sum(wants, base)
    // With two hills at most one slot is left over. Equal remainders go to
    // the higher score, then to the lower hill id, which is the leader.
    pure def share(h: str): int =
      if (bug=="strict") (if (h==lead) want(h) else 0)
      else base(h) + (if (spare > 0 and (rest(h) > rest(other(h))
        or (rest(h)==rest(other(h)) and h==lead))) 1 else 0)
    if (wants==Set() or budget <= 0) n
    else [lead, other(lead)].foldl(n, (acc, h) =>
      if (wants.contains(h)) grants(x, acc, h, least(share(h), want(h)), bug) else acc)
  }
  pure def isCapped(x: Input, n: Cells): bool = H.exists(h => runs(x, h)
    and count(n, h) < maxLeft(x, h) and tierRoom(x, n, h) <= 0 and placeable(x, n, h))

  // Faults applied to a finished set of cells. Each picks one hill and worker.
  pure def spoil(x: Input, n: Cells, bug: str): Cells = {
    pure def open(h: str): bool = runs(x, h) and count(n, h) < maxLeft(x, h)
    val spots = tuples(H, W).filter(((h, w)) =>
      if (bug=="overbook") open(h) and tierRoom(x, n, h) > 0 and fits(x, h, w)
      else if (bug=="overfill") runs(x, h) and count(n, h)==maxLeft(x, h)
        and tierRoom(x, n, h) > 0 and sinks(x, n, h)==Set(w)
      else if (bug=="crossTier") open(h) and tierRoom(x, n, h)==0
        and x.f + x.o > count(n, "a") + count(n, "b") and sinks(x, n, h)==Set(w)
      else if (bug=="wakePaused") not(runs(x, h)) and maxLeft(x, h) > 0
        and tierRoom(x, n, h) > 0 and fits(x, h, w) and load(n, w) < free(x, w)
      else false)
    val drained = tuples(H, W).filter(((h, w)) => bug=="useDrained" and n.get((h, w)) > 0
      and x.workers.get(other(w)).state!="ok" and load(n, other(w)) < free(x, other(w)))
    if (spots!=Set()) spots.fold((n, false), (acc, c) =>
      if (acc._2) acc else (plus(acc._1, c._1, c._2, 1), true))._1
    else drained.fold((n, false), (acc, c) => if (acc._2) acc else
      (acc._1.plus(c._1, c._2, -1).plus(c._1, other(c._2), 1), true))._1
  }
  pure def allocate(x: Input, bug: str): Plan = {
    val first = if (bug=="lowFirst") other(leader(x)) else leader(x)
    val mins = [first, other(first)].foldl(none, (acc, h) => grants(x, acc, h, minLeft(x, h), bug))
    // Each useful round places a slot and a plan has at most four.
    val full = range(0, if (bug=="oneRound") 1 else 4).foldl(mins, (acc, _) => fill(x, acc, bug))
    val n = spoil(x, full, bug)
    val up = W.filter(w => x.workers.get(w).state=="ok")
    { n: n,
      slots: H.mapBy(h => count(n, h) + (if (bug=="miscount" and n.get((h, "u")) > 0
        and n.get((h, "v")) > 0) 1 else 0)),
      total: count(n, "a") + count(n, "b"),
      paused: H.filter(h => not(runs(x, h))),
      compute: up.map(w => x.workers.get(w).hw).mapBy(hw =>
        sum(up.filter(w => x.workers.get(w).hw==hw), w => free(x, w))),
      capped: if (bug=="flagFull") count(n, "a") + count(n, "b") == x.f + x.o
        else isCapped(x, n) }
  }

  // The bounded input space.
  pure def hill(m: (int, int, int), score: (int, int), tier: str, state: str): Hill =
    {min:m._1, max:m._2, active:m._3, num:score._1, den:score._2, tier:tier, state:state}
  pure def worker(tags: Set[str], room: (int, int), bps: int, sat: bool): Worker =
    {hw:"x", tags:tags, max:room._1, active:room._2, bps:bps, sat:sat, state:"ok"}
  pure def input(a: Hill, b: Hill, u: Worker, v: Worker, f: int, o: int, pack: bool): Input =
    {hills:Map("a"->a, "b"->b), workers:Map("u"->u, "v"->v), f:f, o:o, pack:pack}
  // New slots: up to 2, 1 then up to 2, all 2 at once.
  pure val needs = Set((0, 2, 0), (2, 3, 1), (2, 2, 0))
  // Equal scores 2/2 and 1/1, b twice a, a four times b.
  pure val scores = Set(((2, 2), (1, 1)), ((1, 1), (2, 1)), ((4, 1), (1, 1)))
  pure val some = Set(Set("a"), Set("b"), H)
  pure val kinds = Set("frontier", "oss", "any")

  pure val mixes = tuples(needs, needs, scores, some, some,
    Set((1, 1), (2, 1), (1, 2), (2, 2)), Set(1, 2, 3, 4), Set(false, true))
  pure def mix(t) = input(hill(t._1, t._3._1, "any", "run"), hill(t._2, t._3._2, "any", "run"),
    worker(t._4, (t._6._1, 0), 0, false), worker(t._5, (t._6._2, 0), 0, false), 1, t._7 - 1, t._8)
  pure val tiers = tuples(needs, needs, scores, kinds, kinds, Set(0, 1, 2), Set(0, 1, 2),
    Set(Set("a"), H))
  pure def tier(t) = input(hill(t._1, t._3._1, t._4, "run"), hill(t._2, t._3._2, t._5, "run"),
    worker(H, (2, 0), 0, false), worker(t._8, (1, 0), 0, false), t._6, t._7, false)
  pure val rooms = Set((0, 0), (1, 0), (2, 0), (2, 2), (4, 2), (3, 1))
  pure val loads = tuples(rooms, rooms, Set(0, 5000), Set(0, 5000, 10000), Set(false, true),
    Set(false, true), Set(1, 2, 3), Set(Set("a"), H))
  pure def loaded(t) = input(hill((0, 2, 0), (2, 2), "any", "run"),
    hill((0, 1, 0), (1, 1), "any", "run"),
    worker(t._8, t._1, t._3, t._5), worker(H, t._2, t._4, t._6), t._7, 0, false)
  pure val hillStates = Set("run", "manual", "stalled", "circuit")
  pure val gates = tuples(hillStates, hillStates, Set("ok", "drain", "sick", "witness"),
    Set("ok", "drain"), Set("x", "y"), Set((0, 2, 0), (2, 2, 0), (1, 1, 2)), Set(Set(), H), Set(1, 3))
  pure def gated(t) = {
    val u = worker(H, (2, 0), 0, false)
    input(hill(t._6, (2, 2), "any", t._1), hill((2, 2, 0), (3, 3), "oss", t._2),
      {...u, state:t._3, hw:t._5}, {...u, state:t._4, tags:t._7}, 1, t._8, false)
  }

  // The domain: all inputs of a step. call gives the one result for each.
  pure val domain: List[Set[Input]] =
    [mixes.map(mix), tiers.map(tier), loads.map(loaded), gates.map(gated)]
  pure def call(i: Input, bug: str): {x: Input, p: Plan} = {x: i, p: allocate(i, bug)}

  var x: Input
  var p: Plan
  // For init and the fixed faults. step makes its own call, with no detour.
  action pick(i: Input, bug: str): bool = {
    val r = call(i, bug)
    all {x'=r.x, p'=r.p}
  }
  action init = {
    val idle = {...worker(Set(), (0, 0), 0, false), state:"drain"}
    val off = hill((1, 1, 2), (2, 2), "any", "manual")
    pick(input(off, off, idle, idle, 0, 0, false), "")
  }
  action step = {
    nondet k = domain.indices().oneOf()
    nondet i = domain[k].oneOf()
    val r = call(i, "")
    all {x'=r.x, p'=r.p}
  }

  // Each fault runs on one fixed input of domain, so that no seed matters.
  pure val upTo2 = (0, 2, 0)
  pure val even = ((2, 2), (1, 1))
  pure def plain(need: (int, int, int), u: Set[str], v: Set[str], room: (int, int), slots: int): Input =
    mix((need, need, even, u, v, room, slots, false))
  pure def onePaused(a: str, b: str, v: str): Input = gated((a, b, "ok", v, "x", upTo2, H, 3))
  action overbook = pick(plain(upTo2, Set("a"), Set("b"), (1, 2), 4), "overbook")
  action overfill = pick(plain(upTo2, Set("a"), Set("a"), (2, 1), 4), "overfill")
  action crossTier =
    pick(tier((upTo2, upTo2, even, "frontier", "frontier", 1, 1, Set("a"))), "crossTier")
  action wakePaused = pick(onePaused("manual", "run", "ok"), "wakePaused")
  action useDrained = pick(onePaused("run", "manual", "drain"), "useDrained")
  action miscount = pick(plain(upTo2, Set("a"), Set("a"), (1, 1), 2), "miscount")
  action lowFirst = pick(plain((2, 2, 0), H, H, (1, 1), 2), "lowFirst")
  action oneRound = pick(plain(upTo2, Set("a"), Set("b"), (1, 2), 4), "oneRound")
  action strict = pick(plain(upTo2, H, H, (1, 1), 2), "strict")
  action firstFit = pick(plain(upTo2, Set("a"), Set("a"), (2, 2), 2), "firstFit")
  action flagFull = pick(plain(upTo2, Set("a"), Set("a"), (1, 1), 2), "flagFull")

  // Properties of an input and its plan. They count slots per hill and use
  // Hall bounds, never the search, the rounds or the grant order above.
  pure def boundWorkers(i: Input, n: Cells): bool = W.forall(w => load(n, w) <= free(i, w))
  pure def boundHills(i: Input, n: Cells): bool = H.forall(h => count(n, h) <= maxLeft(i, h))
  pure def inferenceOK(i: Input, c: str -> int): bool = all {
    sum(H.filter(h => i.hills.get(h).tier=="frontier"), h => c.get(h)) <= i.f,
    sum(H.filter(h => i.hills.get(h).tier=="oss"), h => c.get(h)) <= i.o,
    c.get("a") + c.get("b") <= i.f + i.o
  }
  pure def computeOK(i: Input, c: str -> int): bool = Set(Set("a"), Set("b"), H).forall(g =>
    sum(g, h => c.get(h)) <= sum(W.filter(w => g.exists(h => fits(i, h, w))), w => free(i, w)))
  pure def counts(n: Cells): str -> int = H.mapBy(h => count(n, h))
  pure def more(n: Cells, h: str): str -> int = counts(n).setBy(h, c => c + 1)
  pure def open(i: Input, n: Cells, h: str): bool = runs(i, h) and count(n, h) < maxLeft(i, h)

  pure def eligible(i: Input, n: Cells): bool =
    tuples(H, W).forall(((h, w)) => n.get((h, w)) > 0 implies (runs(i, h) and fits(i, h, w)))
  pure def added(q: Plan): bool = and {
    H.forall(h => q.slots.get(h)==count(q.n, h)),
    q.total==sum(H, h => q.slots.get(h)),
    tuples(H, W).forall(c => q.n.get(c) >= 0)
  }
  // The leading hill gets as much of its minimum as it could get alone, the
  // other hill as much as is then still possible beside that.
  pure def minimums(i: Input, n: Cells): bool = {
    val lead = leader(i)
    val last = other(lead)
    pure def due(h: str): Set[int] = if (runs(i, h)) 0.to(minLeft(i, h)) else Set(0)
    pure def can(j: int, k: int): bool = {
      val c = Map(lead->j, last->k)
      inferenceOK(i, c) and computeOK(i, c)
    }
    val j = due(lead).filter(k => can(k, 0)).fold(0, most)
    count(n, lead) >= j and count(n, last) >= due(last).filter(k => can(j, k)).fold(0, most)
  }
  pure def exhausted(i: Input, n: Cells): bool = H.forall(h => open(i, n, h) implies
    not(inferenceOK(i, more(n, h)) and computeOK(i, more(n, h))))
  // Hills that compete for the same tier and workers: one below its maximum
  // is less than one slot short of its score share of the extra slots.
  pure def proportional(i: Input, n: Cells): bool = {
    val extra = H.mapBy(h => count(n, h) - minLeft(i, h))
    val same = i.hills.get("a").tier==i.hills.get("b").tier
      and W.forall(w => fits(i, "a", w)==fits(i, "b", w))
    (same and H.forall(h => runs(i, h) and extra.get(h) >= 0)) implies
      H.forall(h => open(i, n, h) implies
        (extra.get(h) + 1)*sum(H, g => weight(i, g)) > sum(H, g => extra.get(g))*weight(i, h))
  }
  // No slot sits on a worker while a better one for its hill has room.
  pure def placed(i: Input, n: Cells): bool = tuples(H, W).forall(((h, w)) => {
    val z = other(w)
    val kw = i.workers.get(w)
    val kz = i.workers.get(z)
    (n.get((h, w)) > 0 and fits(i, h, w) and fits(i, h, z) and load(n, z) < free(i, z)) implies
      if (i.pack) kw.tags.size() < kz.tags.size() or (kw.tags.size()==kz.tags.size() and w=="u")
      else if (kw.sat!=kz.sat) kz.sat
      else pressed(kw, kw.active + n.get((h, w)) - 1)*kz.max
        <= pressed(kz, kz.active + load(n, z))*kw.max
  })
  pure def flagged(i: Input, q: Plan): bool = q.capped==H.exists(h =>
    open(i, q.n, h) and computeOK(i, more(q.n, h)) and not(inferenceOK(i, more(q.n, h))))

  val inv_worker_room = boundWorkers(x, p.n)
  val inv_hill_max = boundHills(x, p.n)
  val inv_inference = inferenceOK(x, counts(p.n))
  val inv_eligible = eligible(x, p.n)
  val inv_totals = added(p)
  val inv_minimums = minimums(x, p.n)
  val inv_exhausted = exhausted(x, p.n)
  val inv_proportional = proportional(x, p.n)
  val inv_placement = placed(x, p.n)
  val inv_capped_flag = flagged(x, p)
  // For the exhaustive test: the properties a plan breaks.
  pure def broken(i: Input, q: Plan): Set[str] = Set(
    ("inv_worker_room", boundWorkers(i, q.n)), ("inv_hill_max", boundHills(i, q.n)),
    ("inv_inference", inferenceOK(i, counts(q.n))), ("inv_eligible", eligible(i, q.n)),
    ("inv_totals", added(q)), ("inv_minimums", minimums(i, q.n)),
    ("inv_exhausted", exhausted(i, q.n)), ("inv_proportional", proportional(i, q.n)),
    ("inv_placement", placed(i, q.n)), ("inv_capped_flag", flagged(i, q))
  ).filter(c => not(c._2)).map(c => c._1)

  pure def unmet(i: Input, q: Plan, h: str): bool = runs(i, h) and count(q.n, h) < minLeft(i, h)
  val reassigned = allocate(x, "noShift").n != p.n
  val minimumsCutByCompute = H.exists(h => unmet(x, p, h)) and not(p.capped)
  val minimumsCutByInference = H.exists(h => unmet(x, p, h)) and p.capped
  val oneTierFull = p.capped and p.total < x.f + x.o
  val anyUsesBothTiers = tierUsed(x, p.n, "any") > most(x.f, x.o)
  val laterRound = allocate(x, "oneRound").n != p.n
  val split = H.exists(h => p.n.get((h, "u")) > 0 and p.n.get((h, "v")) > 0)
  val packed = x.pack and allocate({...x, pack:false}, "").n != p.n
  val saturatedUsed = tuples(H, W).exists(((h, w)) => p.n.get((h, w)) > 0 and x.workers.get(w).sat)
  val pausedSkipped = p.paused!=Set() and p.total > 0
  val workerSkipped = p.total > 0 and W.exists(w => x.workers.get(w).state!="ok")
  val allServed = p.total==4
}
