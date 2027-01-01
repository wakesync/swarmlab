// covered_files: src/swarmlab/core/snapshot_tiers.py, src/swarmlab/sandbox/snapshot_tiers.py
// last_checked_digest: 473d1c4c165d8f662418cc97ae6b66fe5923c7c5d3d8bf8755a7d34f59f5b462
// One pristine base and two private generations of one tenant, one writer, one reader.
// L1 and L3 share a device, L2 has its own. A tier's new files wait in "<tier>.new".
// Every modeled save and abstract file-set step is a crash point. lock names the ledger transaction in
// progress, or the restart: down, purged, saved. A lease token is "w" (writer) or "r" (reader).
// Purge, clean, read, verify and fence belong to sandbox/checkpoint.py and are modelled only.
// Not modelled: a second writer at the same time (a lost writer leaves its row behind),
// eviction order, digests, separate attempts and tenants, file contents and lock timing.
module snapshot_tiers_lifecycle {
  type Row = { tier: str, parent: str, charge: int, mappings: int, leases: Set[str],
    staging: bool, moving: bool, deleting: bool, fenced: bool }
  type File = (str, str)
  type State = { rows: str -> Row, files: Set[File], reader: str, view: Set[File],
    job: str, phase: str, lock: str, victim: str }
  type Job = { key: str, tier: str, parent: str, charge: int, pin: str }
  type Edge = { op: str, s: State }

  // Capacity 60, scratch 1: captures stop at 42, moves at 47. Of 50 and 30 bytes on the
  // two devices, a write leaves the scratch space and a fifth free.
  pure val CAPTURES = 42
  pure val MOVES = 47
  pure val PRIVATE = 34
  pure val HOT = 39
  pure val COLD = 23
  pure val jobs: str -> Job = Map(
    "base" -> { key: "base", tier: "L3", parent: "", charge: 12, pin: "" },
    "first" -> { key: "a", tier: "L1", parent: "", charge: 14, pin: "" },
    "delta" -> { key: "b", tier: "L1", parent: "a", charge: 15, pin: "a" },
    "based" -> { key: "b", tier: "L1", parent: "base", charge: 17, pin: "base" },
    "full" -> { key: "b", tier: "L1", parent: "", charge: 23, pin: "" },
    "wide" -> { key: "b", tier: "L1", parent: "", charge: 26, pin: "" },
    "moveA" -> { key: "a", tier: "L2", parent: "", charge: 0, pin: "a" },
    "moveB" -> { key: "b", tier: "L2", parent: "", charge: 0, pin: "b" })
  pure val news = Map("L1" -> "L1.new", "L2" -> "L2.new", "L3" -> "L3.new")
  pure val empty: State = { rows: Map(), files: Set(), reader: "", view: Set(),
    job: "", phase: "", lock: "", victim: "" }

  var s: State
  var before: State
  var op: str
  action init = all { s' = empty, before' = empty, op' = "" }

  pure def has(x: State, k: str): bool = x.rows.keys().contains(k)
  pure def drop(rows: str -> Row, k: str): str -> Row =
    rows.keys().exclude(Set(k)).mapBy(i => rows.get(i))
  pure def sum(ks: Set[str], f: (str) => int): int = ks.fold(0, (n, k) => n + f(k))
  pure def cold(f: File): bool = Set("L2", "L2.new").contains(f._1)
  // No parent has a parent of its own here.
  pure def chain(rows: str -> Row, k: str): Set[str] = Set(k, rows.get(k).parent).exclude(Set(""))
  pure def sound(rows: str -> Row, k: str): bool = chain(rows, k).forall(i =>
    rows.keys().contains(i) and not(rows.get(i).fenced or rows.get(i).staging or rows.get(i).deleting))
  pure def lease(r: Row, t: str): Row =
    { ...r, leases: r.leases.union(Set(t)), mappings: r.mappings + 1 }
  pure def release(r: Row, t: str): Row =
    if (r.leases.contains(t)) { ...r, leases: r.leases.exclude(Set(t)), mappings: r.mappings - 1 } else r
  pure def pinned(rows: str -> Row, k: str): bool =
    rows.get(k).mappings > 0 or rows.keys().exists(i => rows.get(i).parent == k)
  pure def mapped(rows: str -> Row, k: str, own: bool): bool = rows.keys().exists(i =>
    chain(rows, i).contains(k) and
      rows.get(i).mappings - (if (own and i == k and rows.get(i).leases.contains("w")) 1 else 0) > 0)
  pure def charged(rows: str -> Row): int =
    sum(rows.keys(), k => rows.get(k).charge * (if (rows.get(k).moving) 2 else 1))
  pure def stored(x: State, isCold: bool): int = x.files.fold(0, (n, f) =>
    if (cold(f) == isCold and has(x, f._2)) n + x.rows.get(f._2).charge else n)
  pure def idleBase(rows: str -> Row, protect: str): bool =
    rows.keys().contains("base") and protect != "base" and not(pinned(rows, "base")) and {
      val r = rows.get("base")
      not(r.fenced or r.staging or r.deleting)
    }

  // Does a write fit now? Files on the device, writes that were promised space, and the quota.
  pure def short(x: State, need: int, toCold: bool): bool = {
    val waiting = sum(x.rows.keys(), k => {
      val r = x.rows.get(k)
      if ((r.staging or r.moving) and (r.moving or r.tier == "L2") == toCold) r.charge else 0
    })
    stored(x, toCold) + waiting + need > (if (toCold) COLD else HOT)
  }
  pure def over(x: State, need: int, toCold: bool): bool =
    charged(x.rows) + need > (if (toCold) MOVES else CAPTURES)
  pure def without(x: State, k: str): State =
    { ...x, rows: drop(x.rows, k), files: x.files.filter(f => f._2 != k) }
  // "" refuses, "fit" records the write, "evict" removes the idle base first.
  pure def room(x: State, need: int, toCold: bool, protect: str, bug: str): str = {
    val rest = without(x, "base")
    if ((bug == "overfill" or not(short(x, need, toCold)))
      and (bug == "overcommit" or not(over(x, need, toCold)))) "fit"
    else if (not(idleBase(x.rows, protect))) ""
    else if (bug == "greedy" or not(short(rest, need, toCold) or over(rest, need, toCold))) "evict"
    else ""
  }
  pure def idle(x: State): State = { ...x, job: "", phase: "", lock: "", victim: "" }
  pure def unpinJob(x: State): str -> Row = {
    val pin = if (x.job == "") "" else jobs.get(x.job).pin
    if (x.phase == "ready" and x.rows.keys().contains(pin)) x.rows.set(pin, release(x.rows.get(pin), "w"))
    else x.rows
  }

  pure val none: Set[Edge] = Set()
  pure def go(o: str, x: State): Set[Edge] = Set({ op: o, s: x })

  pure def begin(x: State, o: str): Set[Edge] = {
    val j = jobs.get(o)
    val allowed = x.job == "" and (
      if (j.tier == "L2") has(x, j.key) and sound(x.rows, j.key) and x.rows.get(j.key).tier == "L1"
        and not(mapped(x.rows, j.key, false))
      else (o == "base" or not(has(x, j.key))) and (j.pin == "" or (has(x, j.pin) and sound(x.rows, j.pin))))
    val rows = if (allowed and j.pin != "") x.rows.set(j.pin, lease(x.rows.get(j.pin), "w")) else x.rows
    if (allowed) go(o, { ...x, rows: rows, job: o, phase: "ready" }) else none
  }
  pure def reserve(x: State, bug: str): Set[Edge] = {
    val j = jobs.get(x.job)
    val k = j.key
    val move = j.tier == "L2"
    val parent = if (move and has(x, k)) x.rows.get(k).parent else j.parent
    val need = if (move and has(x, k)) x.rows.get(k).charge else j.charge
    val own = sum(x.rows.keys().exclude(Set("base")), i => x.rows.get(i).charge)
    val source = if (move) has(x, k) and {
        val r = x.rows.get(k)
        r.tier == "L1" and not(r.moving or r.deleting or r.fenced) and not(mapped(x.rows, k, true))
      } else not(has(x, k))
    val admitted = x.lock == "evicted" or (source
      and (parent == "" or bug == "admitFenced" or sound(x.rows, parent))
      and (move or k == "base" or own + need <= PRIVATE or bug == "overdraw"))
    val answer = if (admitted) room(x, need, move, parent, bug) else ""
    val freed = if (j.pin == "") x.rows else {
      val r = x.rows.get(j.pin)
      x.rows.set(j.pin, if (bug == "keepCount") { ...release(r, "w"), mappings: r.mappings } else release(r, "w"))
    }
    val row = { tier: j.tier, parent: parent, charge: need, mappings: 0, leases: Set(),
      staging: true, moving: false, deleting: false, fenced: k != "base" }
    if (answer == "evict") go("reserve", { ...x, lock: "evict", victim: "base",
      rows: x.rows.set("base", { ...x.rows.get("base"), deleting: true }) })
    else if (answer == "fit") go("reserve", { ...x, phase: "reserved", lock: "",
      rows: if (move) freed.set(k, { ...freed.get(k), moving: true }) else freed.put(k, row) })
    else none
  }
  pure def commit(x: State, bug: str): Set[Edge] = {
    val j = jobs.get(x.job)
    val r = x.rows.get(j.key)
    val baseGood = r.parent == "" or (not(x.rows.get(r.parent).deleting)
      and (not(x.rows.get(r.parent).fenced) or bug == "publishFenced"))
    val moveGood = j.tier != "L2" or (r.moving and not(r.fenced)
      and (bug == "moveRead" or not(mapped(x.rows, j.key, false))))
    val ready = x.phase == "renamed" or (bug == "commitFirst" and x.phase == "staged")
    if (ready and has(x, j.key) and baseGood and moveGood) go("commit", { ...x, phase: "committed",
      rows: x.rows.set(j.key, { ...r, tier: j.tier, staging: false, moving: false }) })
    else none
  }
  // The files go first, so that a full device can still record the rollback.
  pure def rollback(x: State, bug: str): Set[Edge] = {
    val j = jobs.get(x.job)
    val k = j.key
    val kept = x.files.exclude(Set((news.get(j.tier), k)))
    val pending = has(x, k) and (x.rows.get(k).staging or x.rows.get(k).moving)
    val unused = has(x, k) and x.rows.get(k).fenced and j.tier == "L1"
      and (bug == "undoBlind" or not(pinned(x.rows, k)))
    if (Set("", "ready").contains(x.phase)) none
    else if (pending) go("fail", { ...x, lock: "undo", files: kept.exclude(Set((j.tier, k))) })
    else if (unused) go("fail", { ...x, lock: "undo", files: kept.filter(f => f._2 != k) })
    else go("fail", idle({ ...x, files: kept }))
  }
  pure def settle(x: State, bug: str): Set[Edge] = {
    val k = jobs.get(x.job).key
    val r = x.rows.get(k)
    go("settle", idle({ ...x, rows: if (r.moving and (bug != "dropMove" or pinned(x.rows, k)))
      x.rows.set(k, { ...r, moving: false }) else drop(x.rows, k) }))
  }
  // Delete files only after the mark is saved. Discard is for fenced generations.
  pure def remove(x: State, o: str, k: str, fencedOnly: bool, bug: str): Set[Edge] =
    if (not(has(x, k))) none else {
      val r = x.rows.get(k)
      if (r.staging or r.moving or r.fenced != fencedOnly or (pinned(x.rows, k) and bug != "pull")) none
      else go(o, { ...x, lock: "reap", victim: k,
        rows: x.rows.set(k, { ...r, deleting: r.deleting or r.fenced or bug != "eraseFirst" }) })
    }
  // Reading and verifying lease the generation and remember where its files were.
  pure def open(x: State, o: str, k: str, verify: bool): Set[Edge] =
    if (x.reader != "" or not(has(x, k))) none else {
      val r = x.rows.get(k)
      val good = if (verify) r.fenced and not(r.staging or r.deleting)
          and (r.parent == "" or sound(x.rows, r.parent))
        else sound(x.rows, k)
      if (good) go(o, { ...x, reader: k, rows: x.rows.set(k, lease(r, "r")),
        view: chain(x.rows, k).map(i => (x.rows.get(i).tier, i)).intersect(x.files) }) else none
    }
  pure def unread(x: State, rows: str -> Row): State = { ...x, reader: "", view: Set(),
    rows: if (rows.keys().contains(x.reader)) rows.set(x.reader, release(rows.get(x.reader), "r")) else rows }
  pure def fence(x: State, o: str, k: str): Set[Edge] =
    if (not(has(x, k)) or x.rows.get(k).fenced or x.rows.get(k).staging or x.rows.get(k).deleting) none
    else go(o, { ...x, rows: x.rows.set(k, { ...x.rows.get(k), fenced: true }) })
  // The verifier clears the fence only if it read every file of the chain.
  pure def confirm(x: State): Set[Edge] = if (not(has(x, x.reader))) none else {
    val r = x.rows.get(x.reader)
    if (r.fenced and (r.parent == "" or sound(x.rows, r.parent)) and x.view.size() == chain(x.rows, x.reader).size())
      go("confirm", unread(x, x.rows.set(x.reader, { ...r, fenced: false }))) else none
  }

  pure def running(x: State, bug: str): Set[Edge] = Set(
    jobs.keys().map(o => begin(x, o)).flatten(),
    if (x.phase == "ready") reserve(x, bug).union(go("abandon", idle({ ...x, rows: unpinJob(x) }))) else none,
    if (x.phase == "reserved") go("write", { ...x, phase: "staged",
      files: x.files.union(Set((news.get(jobs.get(x.job).tier), jobs.get(x.job).key))) }) else none,
    if (x.phase == "staged") go("rename", { ...x, phase: "renamed",
      files: x.files.exclude(Set((news.get(jobs.get(x.job).tier), jobs.get(x.job).key)))
        .union(Set((jobs.get(x.job).tier, jobs.get(x.job).key))) }) else none,
    if (x.job == "") none else commit(x, bug).union(rollback(x, bug)),
    if (x.phase == "committed") go("done", idle({ ...x, files: if (jobs.get(x.job).tier == "L2")
      x.files.exclude(Set(("L1", jobs.get(x.job).key))) else x.files })) else none,
    // The rollback itself failed: the row stays until the next reconcile.
    if (Set("reserved", "staged", "renamed").contains(x.phase)) go("lost", idle({ ...x,
      files: x.files.exclude(Set((news.get(jobs.get(x.job).tier), jobs.get(x.job).key))) })) else none,
    remove(x, "reapBase", "base", false, bug), remove(x, "reapA", "a", false, bug),
    remove(x, "reapB", "b", false, bug), remove(x, "discardBase", "base", true, bug),
    remove(x, "discardA", "a", true, bug), remove(x, "discardB", "b", true, bug),
    open(x, "readBase", "base", false), open(x, "readA", "a", false), open(x, "readB", "b", false),
    open(x, "verifyBase", "base", true), open(x, "verifyA", "a", true), open(x, "verifyB", "b", true),
    fence(x, "fenceBase", "base"), fence(x, "fenceA", "a"), fence(x, "fenceB", "b"), confirm(x),
    if (x.reader == "") none else go("unread", unread(x, x.rows)),
    if (x.job == "") purge(x) else none).flatten()

  pure def purge(x: State): Set[Edge] = go("purge", { ...x, lock: "purged",
    files: x.files.filter(f => not(has(x, f._2) and x.rows.get(f._2).deleting
      and news.keys().contains(f._1))) })
  pure def clean(x: State, bug: str): Set[Edge] = {
    val kept = x.rows.keys().filter(k =>
      not(x.rows.get(k).staging or (x.rows.get(k).deleting and bug != "keepMarked")))
    val alive = if (x.reader == "") Set() else Set("r")
    go("clean", { ...x, lock: "saved", rows: kept.mapBy(k => {
      val held = x.rows.get(k).leases.intersect(alive)
      { ...x.rows.get(k), moving: false, leases: held, mappings: held.size() }
    }) })
  }
  pure def sweep(x: State, bug: str): Set[Edge] = go("sweep", { ...x, lock: "",
    files: x.files.filter(f => has(x, f._2)
      and (x.rows.get(f._2).tier == f._1 or bug == "sweepNames")) })

  pure def relation(x: State, bug: str): Set[Edge] = {
    val evicting = Set("evict", "emptied", "evicted").contains(x.lock)
    val held = Set("reap", "reaped", "undo").contains(x.lock) or evicting
    val main =
      if (x.lock == "") running(x, bug)
      else if (x.lock == "down") purge(x)
      else if (x.lock == "purged") clean(x, bug)
      else if (x.lock == "saved") sweep(x, bug)
      else if (x.lock == "reap" or x.lock == "evict") go("erase", { ...x,
        files: x.files.filter(f => f._2 != x.victim or not(news.keys().contains(f._1))),
        lock: if (x.lock == "reap") "reaped" else "emptied" })
      else if (x.lock == "reaped" or x.lock == "emptied") go("forget", { ...x, victim: "",
        rows: drop(x.rows, x.victim), lock: if (x.lock == "reaped") "" else "evicted" })
      else if (x.lock == "evicted") reserve(x, bug)
      else settle(x, bug)
    // An IO error ends the transaction. What was saved or deleted before stays.
    val abort = if (not(held)) none
      else if (Set("reap", "reaped").contains(x.lock)) go("abort", { ...x, lock: "", victim: "" })
      else go("abort", idle({ ...x, rows: unpinJob(x) }))
    val crash = if (x.lock == "down") none else go("crash", { ...idle(x), reader: "", view: Set(), lock: "down" })
    main.union(abort).union(crash)
  }
  // Sampling only. Five of eight draws follow a path to an eviction, and may crash in it. One
  // disturbs a write that has renamed its files. The others, and these where nothing matches,
  // take failures less often than progress. Every successor stays enabled on every step.
  pure def wanted(x: State): Set[str] =
    if (Set("evict", "emptied", "evicted").contains(x.lock)) Set("erase", "forget", "reserve", "crash")
    else if (x.job != "") Set("reserve", "write", "rename", "commit", "done")
    else if (x.reader != "") Set("confirm", "unread")
    else if (not(has(x, "base"))) Set("base")
    else if (has(x, "b")) (if (x.rows.get("b").fenced) Set("verifyB") else Set("moveB"))
    else if (has(x, "a")) (if (x.rows.get("a").fenced) Set("verifyA") else Set("delta", "moveA"))
    else Set("first", "full")
  pure def weight(o: str): int =
    if (Set("crash", "purge", "abandon", "lost").contains(o)) 1
    else if (Set("abort", "fail", "reapBase", "reapA", "reapB", "discardBase", "discardA", "discardB",
      "fenceBase", "fenceA", "fenceB").contains(o)) 2
    else 8
  pure def trouble(x: State): Set[str] =
    if (x.lock == "undo") Set("abort")
    else if (x.phase == "committed") Set("fail")
    else if (x.phase == "renamed") (if (x.rows.keys().exists(k => x.rows.get(k).fenced
      and not(x.rows.get(k).staging))) Set("fail") else Set("crash", "fenceBase", "fenceA", "fenceB"))
    else Set()
  pure def drawn(edges: Set[Edge], names: Set[str], luck: int): Set[Edge] = {
    val focus = edges.filter(e => names.contains(e.op))
    val likely = edges.filter(e => weight(e.op) >= luck)
    if (names != Set() and focus != Set()) focus else if (likely != Set()) likely else edges
  }
  action protocol(bug: str): bool = {
    nondet race = 1.to(8).oneOf()
    nondet luck = 1.to(8).oneOf()
    nondet edge = drawn(relation(s, bug),
      if (race <= 5) wanted(s) else if (race <= 6) trouble(s) else Set(), luck).oneOf()
    all { s' = edge.s, before' = s, op' = edge.op }
  }
  action step = protocol("")

  val inv_capacity = charged(s.rows) <=
    (if (s.rows.keys().exists(k => s.rows.get(k).moving)) MOVES else CAPTURES)
  val inv_private_quota = sum(s.rows.keys().exclude(Set("base")), k => s.rows.get(k).charge) <= PRIVATE
  val inv_device_reserve = stored(s, true) <= COLD and stored(s, false) <= HOT
  val inv_lease_count = s.rows.keys().forall(k => s.rows.get(k).mappings == s.rows.get(k).leases.size())
  val inv_reader_files = s.view.subseteq(s.files)
  val inv_pins = s.rows.keys().forall(k => {
    val r = s.rows.get(k)
    (r.deleting implies r.leases == Set()) and (r.parent == "" or (has(s, r.parent)
      and not(s.rows.get(r.parent).deleting or s.rows.get(r.parent).staging)))
  })
  val inv_committed_files = s.rows.keys().forall(k => {
    val r = s.rows.get(k)
    r.staging or r.deleting or r.fenced or s.files.contains((r.tier, k))
  })
  val inv_fenced_base = (Set("reserve", "commit").contains(op) and s.job != "" and s.lock == "") implies {
    val parent = s.rows.get(jobs.get(s.job).key).parent
    parent == "" or not(before.rows.get(parent).fenced)
  }
  val inv_eviction_helps = (op == "reserve" and s.lock == "evict") implies {
    val j = jobs.get(s.job)
    val need = if (j.tier == "L2") s.rows.get(j.key).charge else j.charge
    not(short(without(s, "base"), need, j.tier == "L2") or over(without(s, "base"), need, j.tier == "L2"))
  }
  val inv_no_silent_loss = before.rows.keys().forall(k => {
    val r = before.rows.get(k)
    has(s, k) or r.staging or r.deleting or (r.fenced and op == "settle")
  })
  val inv_recovered = op == "sweep" implies (s.rows.keys().forall(k => {
      val r = s.rows.get(k)
      not(r.staging or r.moving or r.deleting) and (r.leases == Set() or s.reader != "")
    }) and s.files.forall(f => has(s, f._2) and s.rows.get(f._2).tier == f._1))

  val evictedToFit = op == "reserve" and before.lock == "evicted" and s.job == "delta"
  val evictedToMove = op == "reserve" and before.lock == "evicted" and s.job == "moveB"
  val demoted = op == "done" and s.rows.keys().exists(k => s.rows.get(k).tier == "L2")
  val staleCopy = s.job == "" and s.lock == "" and s.files.exists(f =>
    f._1 == "L1" and has(s, f._2) and s.rows.get(f._2).tier == "L2")
  val deltaPublished = op == "confirm" and has(s, "b") and s.rows.get("b").parent == "a"
    and not(s.rows.get("b").fenced)
  val crashedMidDelete = op == "crash" and s.rows.keys().exists(k => s.rows.get(k).deleting)
  val crashedMidMove = op == "crash" and s.rows.keys().exists(k =>
    s.rows.get(k).moving and s.files.contains(("L2", k)))
  val crashedMidEviction = op == "crash" and Set("evict", "emptied", "evicted").contains(before.lock)
  val recoveredLive = op == "sweep" and s.reader != ""
  val hollowFence = s.lock == "" and s.rows.keys().exists(k => {
    val r = s.rows.get(k)
    r.fenced and not(r.staging or r.deleting) and not(s.files.contains((r.tier, k)))
  })
  val fencedWhileWriting = op == "fail" and before.phase == "renamed" and {
    val k = jobs.get(before.job).key
    val p = before.rows.get(k).parent
    before.rows.get(k).moving and before.rows.get(k).fenced or (p != "" and before.rows.get(p).fenced)
  }
  val removalRetried = Set("reapBase", "reapA", "reapB").contains(op) and before.rows.get(s.victim).deleting
  val rowLeftBehind = s.job == "" and s.lock == "" and s.rows.keys().exists(k =>
    s.rows.get(k).staging or s.rows.get(k).moving)

  action overcommit = protocol("overcommit")
  action overdraw = protocol("overdraw")
  action overfill = protocol("overfill")
  action keepCount = protocol("keepCount")
  action moveRead = protocol("moveRead")
  action undoBlind = protocol("undoBlind")
  action pull = protocol("pull")
  action commitFirst = protocol("commitFirst")
  action eraseFirst = protocol("eraseFirst")
  action admitFenced = protocol("admitFenced")
  action publishFenced = protocol("publishFenced")
  action greedy = protocol("greedy")
  action dropMove = protocol("dropMove")
  action sweepNames = protocol("sweepNames")
  action keepMarked = protocol("keepMarked")
}
