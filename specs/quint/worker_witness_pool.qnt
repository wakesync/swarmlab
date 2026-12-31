// covered_files: [src/swarmlab/core/witness_pool.py, src/swarmlab/cluster/worker_daemon.py, src/swarmlab/cluster/fleet_runner.py]
// last_checked_digest: 18664d534690200117218f869ec82d79aec1fbcdd68aa0861438df3cae9b4d97
// These slots belong to the daemon. Yielding and reacquiring a coordinator
// lane before any verify request neither reserves a pin nor incurs release debt.
// Which episode gets that lane next is decided before any request, so the arrival
// order there changes no transition here.
// Checkpoint workers reject dedicated witness mode. Interactive captures and
// restores never reserve or release pins; pin transitions here are unchanged.
module worker_witness_pool {
  pure val pins = Set(1, 2)
  pure val verifySlots = 2
  // Each pin denotes a distinct physical core. debt tracks outstanding releases;
  // unsafe tracks surviving cgroups independently of allocator visibility.
  var s: {free: Set[int], boot: Set[int], live: Set[int], quarantine: Set[int],
          unsafe: Set[int], available: int, debt: int, shape: int, event: str}
  action init = s' = {free:pins, boot:Set(), live:Set(), quarantine:Set(), unsafe:Set(), available:verifySlots, debt:0, shape:1, event:"init"}
  def reserve(p, v) = { ...s, free:s.free.exclude(Set(p)), boot:s.boot.union(Set(p)), available:s.available-1, debt:s.debt+1, shape:v, event:"reserve" }
  def finish(p, e, dirty) = { ...s, boot:s.boot.exclude(Set(p)), live:s.live.exclude(Set(p)),
    free: if(dirty) s.free else s.free.union(Set(p)), available:if(dirty) s.available else s.available+1, debt:s.debt-1, event:e,
    quarantine: if(dirty) s.quarantine.union(Set(p)) else s.quarantine,
    unsafe: if(dirty) s.unsafe.union(Set(p)) else s.unsafe }
  action protocol(bug) = {
    nondet p = pins.oneOf()
    nondet v = Set(1,2).oneOf()
    nondet empty = Set(true,false).oneOf()
    any {
      s' = s,
      all { s.free.contains(p), s.debt < verifySlots, v == 1 or bug == "shape",
        s' = if (bug == "overlap") {...reserve(p,v), free:s.free} else reserve(p,v) },
      all { s.boot.contains(p), s' = {...s, boot:s.boot.exclude(Set(p)), live:s.live.union(Set(p)), event:"activate"} },
      all { s.boot.contains(p), s' = finish(p,"bootFailVm",true) },
      all { s.boot.contains(p), s' = finish(p,"bootFailNoVm",false) },
      all { s.live.contains(p), s' = if (bug == "lost") {...finish(p,"close",false), free:s.free}
        else if (bug == "release" and s.debt > 1) {...finish(p,"close",false), debt:s.debt-2}
        else finish(p,"close",false) },
      all { s.live.contains(p), s' = finish(p,"timeout",false) },
      all { s.live.contains(p), s' = if (bug == "dirty") {...finish(p,"dirty",true), free:s.free.union(Set(p))}
        else finish(p,"dirty",true) },
      all { empty, s.quarantine.contains(p), s' = {...s, quarantine:s.quarantine.exclude(Set(p)), unsafe:s.unsafe.exclude(Set(p)), free:s.free.union(Set(p)), available:s.available + (if (bug == "capacity") 2 else 1), event:"sweep"} }
    }
  }
  val inv_disjoint_pins = s.boot.intersect(s.live) == Set() and s.free.intersect(s.boot.union(s.live)) == Set()
  val inv_quarantined_never_allocated = s.unsafe == s.quarantine and s.unsafe.intersect(s.free.union(s.boot).union(s.live)) == Set()
  val inv_pin_conservation = s.free.union(s.boot).union(s.live).union(s.quarantine) == pins
  val inv_no_double_release = s.debt == s.boot.size() + s.live.size()
  val inv_pinned_requires_single_vcpu = s.shape == 1
  val inv_capacity_bounds = s.debt >= 0 and s.debt <= verifySlots and s.available >= 0 and s.available <= verifySlots
  val dirtyQuarantined = s.event == "dirty" and s.quarantine.size() > 0
  val quarantinedCleared = s.event == "sweep" and s.free.size() > 0
  val partialCreateQuarantined = s.event == "bootFailVm" and s.quarantine.size() > 0
  val concurrentTwoSlots = s.live.size() == 2
  action step = protocol("fixed")
  action buggyDirtyStep = protocol("dirty")
  action buggyShapeStep = protocol("shape")
  action buggyOverlapStep = protocol("overlap")
  action buggyLostStep = protocol("lost")
  action buggyReleaseStep = protocol("release")
  action buggyCapacityStep = protocol("capacity")
}
