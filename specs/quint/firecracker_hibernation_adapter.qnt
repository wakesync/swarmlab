// covered_files: src/swarmlab/sandbox/hibernation_adapter.py, src/swarmlab/sandbox/firecracker.py, tests/test_hibernation_adapter.py
// last_checked_digest: ece3e8f53d5afe0bafb133527ad180e06cd5916c754fc5c62f0817922ffb7354
// One source. Each successful control edge means a validated, nonce-bound reply.
// tests/test_hibernation_adapter.py generates its ITF traces with seed 35: the successful path with
// --step=wake --max-steps=14 --max-samples=1, and 200 traces of the full step with --max-steps=40.
module firecracker_hibernation_adapter {
  var s: {phase:str, fenced:bool, traffic:bool, ready:bool, proofs:Set[str],
          spawned:bool, empty:bool, removed:bool, released:bool, wakes:int,
          uncertain:bool, committed:bool, rolled:bool}
  action init = s' = {phase:"active", fenced:false, traffic:false, ready:false, proofs:Set(),
                     spawned:true, empty:false, removed:false, released:false, wakes:0,
                     uncertain:false, committed:false, rolled:false}
  action hold = all { s.phase == "active", s' = {...s, phase:"hold", fenced:true, traffic:false} }
  action pause = all { s.phase == "hold", s' = {...s, phase:"paused"} }
  action seal = all { s.phase == "paused", s' = {...s, phase:"sealed"} }
  // A definite snapshot rejection stays paused. Transport ambiguity never rolls back.
  action rollback = all { Set("paused","sealed").contains(s.phase), s' = {...s, phase:"rollback"} }
  action recover = all { s.phase == "rollbackProbe", s' = {...s, phase:"active", rolled:true, fenced:false} }
  action timeout = all {
    Set("hold","paused","loaded","set_clock","readback","reseed","rebind","probe","rollback","rollbackBind").contains(s.phase),
    s' = {...s, phase:"quarantine", uncertain:true}
  }
  action drain = all { Set("sealed","quarantine","loaded").contains(s.phase), s' = {...s, phase:"empty", empty:true} }
  action remove = all { s.phase == "empty", s' = {...s, phase:"removed", removed:true} }
  action release = all {
    Set("removed","new").contains(s.phase),
    s' = {...s, phase:if (s.uncertain) "dead" else "asleep", released:true, committed:true, wakes:0}
  }
  action allocate = all {
    s.phase == "asleep", s.wakes == 0,
    s' = {...s, phase:"new", wakes:s.wakes+1, released:false, spawned:false, empty:false, removed:false}
  }
  action load = all { s.phase == "new", s' = {...s, phase:"loaded", spawned:true} }
  action prove(from:str, dest:str):bool = all {
    s.phase == from, s' = {...s, phase:dest, proofs:s.proofs.union(Set(dest))}
  }
  action publish = all { s.phase == "probe", s' = {...s, phase:"ready", ready:true, fenced:false} }
  action send = all { not(s.fenced), s' = {...s, traffic:true} }
  action wake = any {
    hold, pause, seal, all {s.phase=="sealed", drain}, remove, all {s.phase=="removed",release},
    allocate, load, prove("loaded","set_clock"), prove("set_clock","readback"),
    prove("readback","reseed"), prove("reseed","rebind"), prove("rebind","probe"), publish
  }
  action step = any {
    wake, drain, release, send, timeout, rollback, prove("rollback","rollbackBind"),
    prove("rollbackBind","rollbackProbe"), recover, all {s.phase=="dead", s'=s}
  }
  val inv_isolated = (s.traffic implies not(s.fenced)) and (not(s.fenced) implies Set("active","ready").contains(s.phase))
  val inv_verified = s.ready implies Set("set_clock","readback","reseed","rebind","probe").subseteq(s.proofs)
  val inv_reclaimed = s.released implies (not(s.spawned) or (s.empty and s.removed))
  val inv_unique = s.wakes <= 1
  val inv_safeRollback = (s.phase=="active" implies not(s.uncertain or s.committed)) and
    (s.rolled implies Set("rollbackBind","rollbackProbe").subseteq(s.proofs)) and (s.uncertain implies s.fenced)
  val ready = s.ready
  val retried = s.released and not(s.spawned)
  val quarantined = s.uncertain
  val resumed = s.rolled
  action badTraffic = any {step, all {s.fenced, s'={...s,traffic:true}}}
  action badProof = any {step, all {s.phase=="loaded", s'={...s,ready:true}}}
  action badRelease = any {step, all {s.phase=="empty", s'={...s,released:true}}}
  action badWake = any {step, all {s.wakes==1, s'={...s,wakes:2}}}
  action badRollback = any {step, all {s.uncertain, s'={...s,phase:"active",rolled:true,fenced:false}}}
}
