// covered_files: src/swarmlab/core/thin_storage.py, src/swarmlab/sandbox/thin_storage.py
// last_checked_digest: a19ad45a1bd06ec0162c010ccd0bfc8f773f7ad6b2cafaef8429f2feddf1fb95
// One template generation, two monotonic child IDs. High abstracts either threshold.
module dm_thin_storage {
  type Device = {phase:str, owner:str, mapped:bool, mounted:bool}
  pure val empty = {phase:"absent",owner:"",mapped:false,mounted:false}
  pure val ids = Set(2,3)
  var s: {base:str, refs:int, disks:int -> Device, cursor:int, high:bool, deletedBusy:bool,recovering:bool,event:str}
  action init = s' = {base:"absent",refs:0,disks:ids.mapBy(_ => empty), cursor:1,high:false,deletedBusy:false,recovering:false,event:""}
  val live = ids.filter(i => s.disks.get(i).phase != "absent")
  val normal = s.with("event", "")
  action updateDisk(i:int,d:Device): bool = s' = normal.with("disks",s.disks.set(i,d))
  action reserve(g:str,bug:str): bool = all {
    s.base == "ready", s.cursor <= 3, not(s.high) or bug == "water", bug == "bind" or live.forall(i => s.disks.get(i).owner != g),
    s' = {...s, cursor:s.cursor+1, refs:if(bug == "refs") s.refs else s.refs+1, event:"allocated",
      disks:s.disks.set(s.cursor,{...empty,phase:"creating",owner:g})}
  }
  action deleteBase(bug:bool): bool = all {
    bug or s.refs == 0, Set("ready","creating").contains(s.base),
    s' = {...normal,base:"deleting",deletedBusy:s.deletedBusy or s.refs > 0}
  }
  action child(i:int,bug:str): bool = {
    val d = s.disks.get(i)
    val retiring = Set("tearing_down","quarantined").contains(d.phase)
    any {
      all {d.phase == "creating", not(d.mapped), updateDisk(i,d.with("mapped",true))},
      all {d.phase == "creating", d.mapped, updateDisk(i,d.with("phase","active"))},
      all {d.phase == "active", not(d.mounted), updateDisk(i,d.with("mounted",true))},
      all {d.mounted, updateDisk(i,d.with("mounted",false))},
      all {live.contains(i), not(retiring), updateDisk(i,d.with("phase","tearing_down"))},
      all {d.phase == "tearing_down", d.mapped, s' = {...normal,disks:s.disks.set(i,d.with("phase","quarantined")),
        cursor:if(bug == "reuse") s.cursor-1 else s.cursor}},
      all {retiring,d.mapped,not(d.mounted),updateDisk(i,d.with("mapped",false))},
      all {retiring,bug == "delete" or (not(d.mapped) and not(d.mounted)),s' = {...s,disks:s.disks.set(i,empty),refs:s.refs-1,
        deletedBusy:s.deletedBusy or d.mapped or d.mounted,
        recovering:s.recovering and live.size() > 1,
        event:if(s.recovering and live.size() == 1) "reconciled" else if(d.phase == "quarantined") "cleared" else ""}}
    }
  }
  action step = any {
    s' = normal.with("high",not(s.high)),
    all {s.high,s' = s.with("event","rejected")},
    all {s.cursor == 1,not(s.high),s' = {...s,base:"creating",cursor:2,event:"allocated"}},
    all {s.base == "creating",s' = normal.with("base","ready")},
    deleteBase(false),
    all {s.base == "deleting",s' = normal.with("base","absent")},
    reserve("a",""),reserve("b",""),child(2,""),child(3,""),
    all {live.size() > 0,s' = {...s,recovering:true,event:"restart",disks:ids.mapBy(i => {
      val d = s.disks.get(i)
      if(Set("active","creating").contains(d.phase)) d.with("phase","tearing_down") else d
    })}}
  }
  val inv_single_guest_binding = live.forall(i => s.disks.get(i).owner != "") and live.map(i => s.disks.get(i).owner).size() == live.size()
  val inv_never_delete_mounted_or_referenced = not(s.deletedBusy) and (live.size() == 0 or s.base == "ready") and ids.forall(i => {
    val d = s.disks.get(i)
    (d.mounted implies d.mapped) and (d.mapped implies live.contains(i))
  })
  val inv_watermark_fail_closed = not(s.high and s.event == "allocated")
  val inv_no_live_id_recycle = live.forall(i => i < s.cursor) and (s.base != "absent" implies s.cursor > 1)
  val inv_refcount_consistent = s.refs == live.size()
  val snapshotActive = live.exists(i => s.disks.get(i).phase == "active")
  val teardownQuarantined = live.exists(i => s.disks.get(i).phase == "quarantined")
  val quarantineCleared = s.event == "cleared"
  val watermarkRejected = s.event == "rejected"
  val restartReconciled = s.event == "reconciled" and live.size() == 0
  action buggyBindStep = any {step,reserve("a","bind")}
  action buggyDeleteStep = any {step,deleteBase(true)}
  action buggyChildDeleteStep = any {step,child(2,"delete")}
  action buggyWaterStep = any {step,reserve("a","water")}
  action buggyReuseStep = any {step,child(2,"reuse")}
  action buggyRefsStep = any {step,reserve("a","refs")}
}
