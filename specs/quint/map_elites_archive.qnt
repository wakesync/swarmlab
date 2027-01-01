// covered_files: src/swarmlab/core/map_elites.py, tests/test_itf_map_elites.py
// last_checked_digest: b2a7fb501fec14269855d763e80df4f2224cd69c6d6ae81858c085af828c366d
// One immutable archive. IDs are single decimal digits, 0 means absent.
// Quality q maximizes; replay also minimizes -q (baseline 0, absolute floor 1,
// relative floor 1/4). One path, path_size at all three churn boundaries.
module map_elites_archive {
  type Elite = {id:int, lines:int, cell:str, q:int, born:int, pulls:int, wins:int}
  type Archive = {rows:Set[Elite], seen:Set[int]}
  type Event = {op:str, id:int, lines:int, q:int, born:int, flag:bool}
  type Reply = {reason:str, accepted:bool, victim:int, top:bool, parents:List[int]}
  pure val empty: Archive = {rows:Set(), seen:Set()}
  pure val nil = {id:0, lines:0, cell:"", q:0, born:0, pulls:0, wins:0}
  pure val start = {op:"init", id:0, lines:0, q:0, born:0, flag:false}
  pure val blank: Reply = {reason:"", accepted:false, victim:0, top:false, parents:[]}
  var s: Archive
  var before: Archive
  var event: Event
  var reply: Reply
  var champion: int
  action init = all {s'=empty, before'=empty, event'=start, reply'=blank, champion'=0}

  pure def bucket(n:int): str = if (n <= 15) "tiny" else if (n <= 60) "small"
    else if (n <= 200) "medium" else "large"
  pure def better(a:Elite,b:Elite): bool = a.q > b.q or (a.q == b.q and
    (a.born < b.born or (a.born == b.born and a.id < b.id)))
  pure def best(xs:Set[Elite]): Elite = xs.fold(nil,(a,b)=>
    if (a.id == 0 or better(b,a)) b else a)
  pure def worst(xs:Set[Elite]): Elite = xs.exclude(Set(best(xs))).fold(nil,(a,b)=>
    if (a.id == 0 or better(a,b)) b else a)
  pure def improves(q:int,r:int): bool = q-r > 1 and 4*(q-r) > (if (r<0) -r else r)

  // SHA-256 order ranks of "seed:id" for seeds 0 and 1. With c=16 and at
  // most one pull per active ID, the exploration advantage of zero pulls is
  // >= 16*sqrt(log(3))*(1-1/sqrt(2)) > 2, larger than fitness + bonus.
  // For equal pulls compare average-rank fitness in quarters plus capped bonus.
  pure def hashRank(seed:int,i:int): int =
    (if (seed==0) [8,5,3,1,7,6,0,4,2] else [8,5,6,1,4,3,0,2,7]).nth(i-1)
  pure def score(xs:Set[Elite],a:Elite): int = {
    val below = xs.filter(b=>b.q<a.q).size()
    val tied = xs.filter(b=>b.q==a.q).size()-1
    val rank = if (xs.size()==1) 4 else (4*below+2*tied)/(xs.size()-1)
    rank + (if (a.wins>a.pulls) 4 else 4*a.wins/(a.pulls+1))
  }
  pure def precedes(xs:Set[Elite],e:Event,a:Elite,b:Elite): bool = {
    val anchor = if (e.flag) best(xs).id else 0
    if (a.id==b.id) false else if (a.id==anchor or b.id==anchor) a.id==anchor
    else if (a.pulls!=b.pulls) a.pulls<b.pulls
    else if (score(xs,a)!=score(xs,b)) score(xs,a)>score(xs,b)
    else hashRank(e.born,a.id)<hashRank(e.born,b.id)
  }
  // Selection event: q is count, born is seed, id excluded, flag reserves best.
  pure def sample(xs:Set[Elite],e:Event,bug:str): List[int] = {
    val pool = xs.filter(a=>a.id!=e.id or bug=="exclude")
    val request = if (bug=="reserve") e.with("flag",false) else e
    [0,1,2].foldl([], (chosen,i)=>{
      val left = pool.filter(a=>not(chosen.indices().exists(j=>chosen.nth(j)==a.id)))
      val pick = left.fold(nil,(a,b)=>if (a.id==0 or precedes(xs,request,b,a)) b else a)
      if (i>=e.q or pick.id==0) chosen else chosen.append(pick.id)
    })
  }

  pure def insert(x:Archive,e:Event,bug:str): (Archive,Reply) = {
    val cell = if (bug=="bin" and x.rows==Set() and e.lines==16) "tiny" else bucket(e.lines)
    val a = {...nil,id:e.id,lines:e.lines,cell:cell,q:e.q,born:e.born}
    val inc = best(x.rows.filter(b=>b.cell==cell))
    val full = x.rows.size()==3 and bug!="overflow"
    val victim = if (inc.id!=0) inc else if (not(full)) nil
      else if (bug=="victim") best(x.rows.exclude(Set(best(x.rows)))) else worst(x.rows)
    val reason = if (x.seen.contains(e.id) and
        (bug!="reuse" or x.rows.exists(b=>b.id==e.id))) "duplicate_attempt"
      else if (e.q<0 and not(e.flag) and bug!="baseline") "worse_than_baseline"
      else if (victim.id!=0 and not(improves(e.q,victim.q)) and
          not(bug=="weak" and e.q>victim.q))
        (if (inc.id!=0) "below_improvement_threshold" else "archive_full")
      else ""
    if (reason!="") (x,blank.with("reason",reason))
    else {
      val rows = x.rows.exclude(Set(victim)).union(Set(a))
      val seen = if (bug=="forget") rows.map(b=>b.id) else x.seen.union(Set(e.id))
      val why = if (inc.id!=0) "replaced_incumbent" else if (full) "evicted_worst_niche" else "new_niche"
      ({rows:rows,seen:seen},{...blank,reason:why,accepted:true,victim:victim.id,top:best(rows)==a})
    }
  }
  action advance(e:Event,bug:str): bool = {
    val result = if (e.op=="insert") insert(s,e,bug)
      else if (e.op=="sample") (s,blank.with("parents",sample(s.rows,e,bug)))
      else {
        val rows = s.rows.map(a=>if (a.id!=e.id) a
          else if (e.op=="pull") a.with("pulls",a.pulls+1)
          else if (e.flag or bug=="credit") a.with("wins",a.wins+1) else a)
        (s.with("rows",rows),blank)
      }
    val top = best(result._1.rows)
    val wrong = best(result._1.rows.exclude(Set(top)))
    all {before'=s,event'=e,s'=result._1,reply'=result._2,
      champion'=if (bug=="tie" and wrong.id!=0 and wrong.q==top.q) wrong.id else top.id}
  }
  action protocol(bug:str): bool = {
    nondet i = 1.to(9).oneOf()
    nondet bit = Set(false,true).oneOf()
    nondet t = Set(0,1).oneOf()
    nondet n = Set(15,16,60,61,200,201).oneOf()
    nondet q = Set(-4,0,1,4,8,10,12).oneOf()
    nondet k = 0.to(4).oneOf()
    nondet skip = 0.to(9).oneOf()
    any {
      advance({op:"insert",id:i,lines:n,q:q,born:t,flag:bit},bug),
      all {not(s.rows.exists(a=>a.id==i and a.pulls>0)),advance({...start,op:"pull",id:i},bug)},
      advance({...start,op:"child",id:i,flag:bit},bug),
      advance({...start,op:"sample",id:skip,q:k,born:t,flag:bit},bug)
    }
  }
  action step = protocol("")
  action binStep = protocol("bin")
  action overflowStep = protocol("overflow")
  action forgetStep = protocol("forget")
  action reuseStep = protocol("reuse")
  action baselineStep = protocol("baseline")
  action weakStep = protocol("weak")
  action victimStep = protocol("victim")
  action tieStep = protocol("tie")
  action creditStep = protocol("credit")
  action excludeStep = protocol("exclude")
  action reserveStep = protocol("reserve")
  val inserting = event.op=="insert"
  val fresh = inserting and not(before.seen.contains(event.id))
  val admissible = fresh and (event.q>=0 or event.flag)
  val prior = best(before.rows)
  val current = best(s.rows)
  val incumbent = best(before.rows.filter(a=>a.cell==bucket(event.lines)))
  val displaced = before.rows.exclude(s.rows)
  val inv_bin = s.rows.forall(a=>a.cell==bucket(a.lines)) and s.rows.map(a=>a.cell).size()==s.rows.size()
  val inv_capacity = s.rows.size()<=3
  val inv_history = and {
    s.rows.map(a=>a.id).size()==s.rows.size(), s.rows.forall(a=>s.seen.contains(a.id)),
    s.seen==(if (reply.accepted) before.seen.union(Set(event.id)) else before.seen) }
  val inv_duplicate = (inserting and not(fresh)) implies
    (not(reply.accepted) and reply.reason=="duplicate_attempt" and s==before)
  val inv_baseline = (fresh and not(admissible)) implies
    (not(reply.accepted) and reply.reason=="worse_than_baseline" and s==before)
  // Check strict gain against the actual victim, independently of victim choice.
  val inv_dominance = admissible implies (if (reply.accepted) and {
    displaced.forall(a=>event.q-a.q>1 and 4*(event.q-a.q)>a.q and 4*(event.q-a.q)> -a.q),
    s.rows.exclude(before.rows).size()==1,
    s.rows.exists(a=>a.id==event.id and a.q==event.q and a.lines==event.lines and
      a.born==event.born and a.pulls==0 and a.wins==0),
    if (incumbent.id!=0) displaced==Set(incumbent) and reply.reason=="replaced_incumbent"
    else if (reply.reason=="new_niche") displaced==Set() else reply.reason=="evicted_worst_niche",
    reply.victim==best(displaced).id
  } else and {
    s==before, reply.victim==0, not(reply.top),
    if (incumbent.id!=0) reply.reason=="below_improvement_threshold" and not(improves(event.q,incumbent.q))
    else reply.reason=="archive_full" and before.rows.size()==3 and not(improves(event.q,worst(before.rows).q))
  })
  val inv_victim = (reply.reason=="evicted_worst_niche") implies and {
    before.rows.size()==3, displaced.size()==1, s.rows.contains(prior),
    displaced.forall(a=>before.rows.forall(b=>not(better(a,b)))) }
  val inv_champion = and {
    champion==current.id, prior.id==0 or not(better(prior,current)),
    reply.top==(reply.accepted and champion==event.id) }
  val inv_counters = Set("child","pull").contains(event.op) implies
    s.rows==before.rows.map(a=>{
      val hit = a.id==event.id
      {...a,pulls:a.pulls+(if (hit and event.op=="pull") 1 else 0),
        wins:a.wins+(if (hit and event.op=="child" and event.flag) 1 else 0)}
    })
  val eligible = s.rows.filter(a=>a.id!=event.id)
  val picks = reply.parents
  val inv_parents = (event.op=="sample") implies and {
    s==before, picks.length()==(if (event.q<eligible.size()) event.q else eligible.size()),
    picks.indices().map(i=>picks.nth(i)).size()==picks.length(),
    picks.indices().forall(i=>eligible.exists(a=>a.id==picks.nth(i) and
      eligible.forall(b=>not(precedes(s.rows,event,b,a)) or
        picks.indices().exists(j=>j<i and picks.nth(j)==b.id)))),
    (event.flag and event.q>0 and eligible.contains(current)) implies picks.head()==champion }

  val added = reply.reason=="new_niche"
  val replaced = reply.reason=="replaced_incumbent"
  val evicted = reply.reason=="evicted_worst_niche"
  val fullDenied = reply.reason=="archive_full"
  val floorDenied = reply.reason=="worse_than_baseline"
  val overridden = reply.accepted and event.q<0
  val exactNoise = reply.reason=="below_improvement_threshold" and incumbent.q==8 and event.q==10
  val stale = reply.reason=="duplicate_attempt" and not(s.rows.exists(a=>a.id==event.id))
  val tied = s.rows.filter(a=>a.q==current.q and a.born==current.born).size()>1
  val pulled = event.op=="pull" and s!=before
  val credited = event.op=="child" and s!=before
  val reserved = event.flag and picks.length()>1 and picks.head()==champion
  val excluded = picks.length()>0 and champion==event.id
  val explored = picks.length()>0 and not(event.flag) and event.id!=champion and picks.head()!=champion
}
