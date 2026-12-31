// covered_files: src/swarmlab/core/firecracker_thin_handoff.py, src/swarmlab/core/thin_storage.py, src/swarmlab/sandbox/firecracker.py, src/swarmlab/sandbox/thin_storage.py, src/swarmlab/cluster/worker_daemon.py, src/swarmlab/sandbox/hibernation_adapter.py
// last_checked_digest: 8614e945d21a45f95d31a4649a2cf0c2674e0a2479276654303f468d134b1c5e
// The seam between a jailed session and the thin pool. dm_thin_storage proves the
// pool alone. Template 1 is ready and stays; two guests share child IDs 2 and 3.
//
// ENVIRONMENT ASSUMPTION, not proved here and stated only once:
// (1) mapper removal without force refuses an open device; (2) no usable jail node
// survives its unlink; (3) no lookup of the node is in flight at that time; (4) no
// device number is reused for a stale node; (5) the owner and the jail namespace keep
// the staged path and its verified device until use. Under it a VMM cannot open a
// snapshot after its unmap, so open requires a mapped disk. The pool unlinks the node
// before it unmaps, and a node it cannot look up keeps the mapping.
//
// VMM: attached means the work device is open. Boot is a one-shot intent to send the
// drive request, not its delivery. The device may be opened late, while still mapped,
// even after the session gave up or the daemon died.
// Session: staging is stored before the snapshot and stays after a failed one, which
// leaves close as the only way out. closed means the VMM is confirmed gone, uncertain means it may still run,
// lost means the daemon died first. One owner calls stage, allow, boot and close in
// turn. A session without a thin disk or closed before launch is left out.
//
// Pool operations and restart outcomes are abstracted. Each action is atomic: it
// assumes uninterrupted publication and cleanup, except for the modeled bind failure
// (unbound). A restart reconciles what an interruption leaves behind.
// Worker lifecycle parts are regression-tested, not modeled. Their order, orphan
// sweep before the pool opens, is a reviewed assumption; worker_daemon.py is covered
// only as a drift fence for it. Deleting an unacknowledged create is allowed here;
// the shell keeps that ID for an operator.
// The checkpoint factory rejects thin workers before opening storage. No
// checkpoint operation can substitute for close or change mapper ownership.
module firecracker_thin_handoff {
  type Guest = {phase:str, disk:int, vmm:str, policy:bool, drive:bool}
  type Disk = {phase:str, owner:str, mapped:bool}
  pure val names = Set("a","b")
  pure val ids = Set(2,3)
  pure val absent = {phase:"absent",owner:"",mapped:false}
  var s: {guests:str -> Guest, disks:int -> Disk, pending:Set[int], cursor:int, event:str}
  action init = s' = {
    guests:names.mapBy(_ => {phase:"fresh",disk:0,vmm:"none",policy:false,drive:false}),
    disks:ids.mapBy(_ => absent), pending:Set(), cursor:2, event:""}

  def isOpen(g:str):bool = Set("fresh","staging","staged","allowed","booted").contains(s.guests.get(g).phase)
  def alive(g:str):bool = Set("running","attached").contains(s.guests.get(g).vmm)
  def attached(i:int):bool = names.exists(g => s.guests.get(g).disk == i and s.guests.get(g).vmm == "attached")
  def retiring(i:int):bool = Set("tearing_down","quarantined").contains(s.disks.get(i).phase)
  action setGuest(g:str, after:Guest, e:str):bool = s' = {...s,guests:s.guests.set(g,after),event:e}
  action setDisk(i:int, after:Disk, e:str):bool = s' = {...s,disks:s.disks.set(i,after),event:e}

  // One pool command under the pool lock. A failure still consumes the ID and ends the
  // session's only attempt. An active snapshot that it failed to bind is queued at once.
  action snapshot(g:str, e:str, left:Disk, bound:bool):bool = all {
    s.guests.get(g).phase == "fresh", s.guests.get(g).vmm == "running", s.cursor <= 3,
    ids.forall(i => s.disks.get(i).owner != g),
    s' = {...s, cursor:s.cursor+1, disks:s.disks.set(s.cursor,left), event:e,
      guests:s.guests.set(g,{...s.guests.get(g),phase:if(bound) "staged" else "staging",disk:if(bound) s.cursor else 0}),
      pending:if(left.phase == "active" and not(bound)) s.pending.union(Set(s.cursor)) else s.pending}
  }
  action boot(g:str, before:str):bool = all {
    s.guests.get(g).phase == before,
    setGuest(g,{...s.guests.get(g),phase:"booted",drive:true},"boot")
  }
  // Both verdicts queue the snapshot. The bug flags drop one duty each.
  action close(g:str, clean:bool, kill:bool, queue:bool):bool = all {
    isOpen(g), s.guests.get(g).vmm != "none",
    s' = {...s, event:if(clean) "close" else "abandon",
      guests:s.guests.set(g,{...s.guests.get(g),phase:if(clean) "closed" else "uncertain",
        vmm:if(clean and kill) "dead" else s.guests.get(g).vmm}),
      pending:if(queue and s.guests.get(g).disk != 0) s.pending.union(Set(s.guests.get(g).disk)) else s.pending}
  }
  // The orphan sweep runs before the pool opens. Its kill can fail.
  action restart(kill:bool, recover:bool, cursor:int):bool = all {
    names.exists(g => s.guests.get(g).vmm != "none"),
    s' = {event:if(kill) "restartKilled" else "restart", pending:Set(), cursor:cursor,
      guests:names.mapBy(g => if(s.guests.get(g).vmm == "none") s.guests.get(g) else {...s.guests.get(g),
        phase:if(isOpen(g)) "lost" else s.guests.get(g).phase,
        vmm:if(kill) "dead" else s.guests.get(g).vmm}),
      disks:ids.mapBy(i => if(recover and s.disks.get(i).phase == "active")
        {...s.disks.get(i),phase:"tearing_down"} else s.disks.get(i))}
  }
  action setback(g:str):bool = any {
    all {alive(g), setGuest(g,{...s.guests.get(g),vmm:"dead"},"exit")},
    close(g,true,true,true),
    close(g,false,false,true)
  }
  action launch(g:str):bool = all {
    s.guests.get(g).phase == "fresh", s.guests.get(g).vmm == "none",
    setGuest(g,{...s.guests.get(g),vmm:"running"},"launch")
  }
  action guest(g:str):bool = any {
    snapshot(g,"snapshot",{phase:"active",owner:g,mapped:true},true),
    any {
      snapshot(g,"rolledBack",absent,false),
      snapshot(g,"unacknowledged",{phase:"tearing_down",owner:g,mapped:false},false),
      snapshot(g,"stuck",{phase:"quarantined",owner:g,mapped:true},false),
      snapshot(g,"unbound",{phase:"active",owner:g,mapped:true},false),
      // Refused before the pool recorded anything, for example under pressure.
      all {s.guests.get(g).phase == "fresh", s.guests.get(g).vmm == "running",
        setGuest(g,{...s.guests.get(g),phase:"staging"},"denied")}
    },
    all {s.guests.get(g).phase == "staged", s.guests.get(g).vmm == "running",
      setGuest(g,{...s.guests.get(g),phase:"allowed",policy:true},"allow")},
    boot(g,"allowed"),
    all {s.guests.get(g).drive, s.guests.get(g).vmm == "running", s.disks.get(s.guests.get(g).disk).mapped,
      setGuest(g,{...s.guests.get(g),vmm:"attached"},"open")}
  }

  // Maintenance sweep. Only the kernel knows whether a device is open, so unmap
  // and refuse split on it. Refusals can also have other causes.
  action retire(i:int, queued:bool):bool = all {
    if(queued) s.pending.contains(i) else s.disks.get(i).phase == "active",
    s' = {...s,pending:s.pending.exclude(Set(i)),disks:s.disks.set(i,{...s.disks.get(i),phase:"tearing_down"}),event:"retire"}
  }
  action unmap(i:int, force:bool):bool = all {
    retiring(i), s.disks.get(i).mapped, force or not(attached(i)),
    setDisk(i,{...s.disks.get(i),mapped:false},"unmap")
  }
  action delete(i:int, force:bool):bool = all {
    retiring(i), force or not(s.disks.get(i).mapped), setDisk(i,absent,"delete")
  }
  action sweep(i:int):bool = any {
    retire(i,true),
    all {retiring(i), s.disks.get(i).mapped, setDisk(i,{...s.disks.get(i),phase:"quarantined"},"refuse")},
    unmap(i,false),
    delete(i,false)
  }

  // Nesting only weights the simulation. A launch competes with setbacks, so that one
  // guest can also start after a restart that the other one's VMM survived.
  action step = any {
    guest("a"), guest("b"), any {sweep(2), sweep(3)},
    any {launch("a"), launch("b"), setback("a"), setback("b"),
      restart(false,true,s.cursor), restart(true,true,s.cursor)}
  }

  val inv_one_live_guest = ids.forall(i => names.filter(g => s.guests.get(g).disk == i
    and (isOpen(g) or s.guests.get(g).vmm == "attached")).size() <= 1)
  val inv_open_device_stays_mapped = ids.forall(i => attached(i) implies s.disks.get(i).mapped)
  val inv_bound_snapshot_not_retired = names.forall(g => (isOpen(g) and s.guests.get(g).disk != 0) implies
    (s.disks.get(s.guests.get(g).disk).phase == "active" and s.disks.get(s.guests.get(g).disk).mapped))
  val inv_policy_before_boot = names.forall(g =>
    (s.guests.get(g).drive or s.guests.get(g).vmm == "attached") implies s.guests.get(g).policy)
  val inv_active_snapshot_accounted = ids.forall(i => s.disks.get(i).phase == "active" implies
    (s.pending.contains(i) or names.exists(g => isOpen(g) and s.guests.get(g).disk == i)))
  val inv_no_live_id_reuse = ids.forall(i => (s.disks.get(i).phase != "absent" or attached(i)) implies i < s.cursor)
  val inv_clean_close_means_vmm_gone = names.forall(g => s.guests.get(g).phase == "closed" implies not(alive(g)))

  // Witnesses. The state has no history, so each one is written such that the last
  // event must have hit the guest or disk it names.
  def gaveUp(g:str):bool = Set("closed","uncertain").contains(s.guests.get(g).phase)
  def holds(g:str, i:int):bool = s.guests.get(g).disk == i
  val bothAttached = names.forall(g => s.guests.get(g).vmm == "attached")
  val partialLeftover = Set("unacknowledged","stuck").contains(s.event)
  val unboundQueued = s.pending.exists(i => names.forall(g => not(holds(g,i))))
  val boundAfterFailedAttempt = names.exists(g => holds(g,3)) and s.disks.get(2) == absent and names.forall(g => not(holds(g,2)))
  val closedWithoutPolicy = names.exists(g => gaveUp(g) and not(holds(g,0)) and not(s.guests.get(g).policy))
  val cleanCloseQueued = names.exists(g => s.guests.get(g).phase == "closed" and s.pending.contains(s.guests.get(g).disk))
  val queuedWhileAttached = s.pending.exists(i => attached(i))
  val openedAfterSessionEnd = s.event == "open" and names.forall(g => s.guests.get(g).vmm == "attached" implies not(isOpen(g)))
  val refusedWhileAttached = s.event == "refuse" and ids.forall(i => s.disks.get(i).phase == "quarantined" implies attached(i))
  val reclaimedAfterUncertain = s.event == "delete" and ids.forall(i => (i < s.cursor and s.disks.get(i) == absent) implies
    names.exists(g => holds(g,i) and s.guests.get(g).phase == "uncertain"))
  val survivedRestart = names.exists(g => s.guests.get(g).phase == "lost" and s.guests.get(g).vmm == "attached")
  val freshIdBesideSurvivor = survivedRestart and names.exists(g => isOpen(g) and not(holds(g,0)))

  action buggyShareStep = any {step, all {
    s.guests.get("a").phase == "fresh", s.guests.get("a").vmm == "running", isOpen("b"), s.guests.get("b").disk != 0,
    setGuest("a",{...s.guests.get("a"),phase:"staged",disk:s.guests.get("b").disk},"snapshot")}}
  action buggyForceStep = any {step, unmap(2,true)}
  action buggyDeleteStep = any {step, delete(2,true)}
  action buggyRetireStep = any {step, retire(2,false)}
  action buggyPolicyStep = any {step, boot("a","staged")}
  action buggySkipStep = any {step, close("a",false,false,false)}
  action buggyForgetStep = any {step, restart(false,false,s.cursor)}
  action buggyReuseStep = any {step, restart(false,true,2)}
  action buggyCleanStep = any {step, close("a",true,false,true)}

  // Run by the ITF test: the witnesses ignore what happened to another guest or disk.
  action observe(ok:bool):bool = all {assert(ok), s' = s}
  action staged(g:str):bool = snapshot(g,"snapshot",{phase:"active",owner:g,mapped:true},true)
  run witnessNotReclaimedThenNew = init.then(launch("a")).then(staged("a")).then(close("a",true,true,true))
    .then(retire(2,true)).then(unmap(2,false)).then(delete(2,false)).then(launch("b")).then(staged("b"))
    .then(observe(not(boundAfterFailedAttempt)))
  run witnessNotOtherGuestQueued = init.then(launch("a")).then(staged("a")).then(close("a",false,false,true))
    .then(launch("b")).then(close("b",true,true,true)).then(observe(not(cleanCloseQueued)))
  run witnessBoundAfterFailure = init.then(launch("a")).then(snapshot("a","rolledBack",absent,false))
    .then(launch("b")).then(staged("b")).then(observe(boundAfterFailedAttempt))
  run witnessCleanQueued = init.then(launch("a")).then(staged("a")).then(close("a",true,true,true))
    .then(observe(cleanCloseQueued))
}
