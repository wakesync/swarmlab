// covered_files: [src/swarmlab/core/multi_host_witness_quorum.py, src/swarmlab/cluster/witness_admission.py, src/swarmlab/cluster/witness_quorum_audit.py, src/swarmlab/mcp/witness.py]
// last_checked_digest: 5e9f1fda1d85de618fa00dc6c4fc5a2326a471b230dc26aa2a8139ed47f6ab1a
// One immutable replay, serialized bookings. Host a and c share an operator.
// A booking's daemon and patch are symbolic originals. Move/restart change the
// probe; host/daemon/patch change the envelope. Disabled events stutter.
module multi_host_witness_quorum {
  type State = { phase:str, host:str, free:bool, drift:str, origin:str, votes:Set[str], count:int }
  pure val initial: State = {phase:"idle", host:"", free:true, drift:"", origin:"", votes:Set(), count:0}
  pure val hosts = Set("a","b","c")
  pure val events = hosts.union(Set("full","execute","move","restart","pass","host","daemon","patch","reject","busy","unknown","retry"))
  pure def owners(v) = v.map(h => if (h == "b") "east" else "west")
  pure def advance(x:State, e:str, bug:str): State = {
    val drift = if (Set("move","restart","host","daemon","patch").contains(e)) e else ""
    if (x.phase == "idle" and (hosts.contains(e) or (e == "full" and bug == "capacity")))
      {...x, phase:"booked", host:if (e == "full") "a" else e, free:e != "full"}
    else if (drift != "" and bug != "binding" and (
        (x.phase == "booked" and Set("move","restart").contains(e)) or
        (x.phase == "running" and Set("host","daemon","patch").contains(e))))
      {...x, phase:"fenced"}
    else if (x.phase == "booked" and Set("execute","move","restart").contains(e))
      {...x, phase:"running", drift:drift}
    else if (x.phase == "running" and Set("busy","unknown").contains(e))
      {...x, phase:e}
    else if (e == "retry" and (x.phase == "busy" or (bug == "retry" and Set("unknown","rejected","approved").contains(x.phase))))
      {...x, phase:"booked", origin:x.phase}
    else if (x.phase == "running" and Set("pass","host","daemon","patch","reject").contains(e)) {
      val votes = if (e == "reject") x.votes else x.votes.union(Set(x.host))
      val n = if (bug == "independence") votes.size() else owners(votes).size()
      val outcome = if (e == "reject") "rejected" else if (n >= 2 or bug == "threshold") "approved" else "idle"
      {...initial, phase:outcome, host:x.host, drift:drift, votes:votes, count:n}
    } else x
  }
  var s: State
  action init = s' = initial
  action protocol(bug) = {
    nondet e = events.oneOf()
    any {
      s' = advance(s,e,bug),
      s' = advance(s,"execute",bug),
      s' = advance(s,"pass",bug),
      s' = advance(s,"retry",bug)
    }
  }
  action step = protocol("")
  val inv_capacity = s.free
  val inv_binding = s.drift == ""
  val inv_independence = s.count == owners(s.votes).size()
  val inv_threshold = (s.phase == "approved" implies s.count >= 2) and (s.phase == "idle" implies s.count < 2)
  val inv_retry = Set("","busy").contains(s.origin)
  val converged = s.phase == "approved"
  val sharedOwner = s.votes == Set("a","c") and s.count == 1
  val deferred = s.phase == "unknown"
  val driftFenced = s.phase == "fenced"
  val retried = s.phase == "running" and s.origin == "busy"
  val refused = s.phase == "rejected"
  action buggyCapacityStep = protocol("capacity")
  action buggyBindingStep = protocol("binding")
  action buggyIndependenceStep = protocol("independence")
  action buggyThresholdStep = protocol("threshold")
  action buggyRetryStep = protocol("retry")
}
