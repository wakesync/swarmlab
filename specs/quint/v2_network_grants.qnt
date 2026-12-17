// covered_files: [src/swarmlab/core/network_grants.py, src/swarmlab/sandbox/network_pep.py]
// last_checked_digest: bdd4e06b78ba64247c6ef96e81ae77245b310c26ec694f17ece74af7ea176ff6
module v2_network_grants {
  type Tap = {phase:str, generation:int, release:int, grant:str, rules:bool, token:str}
  type State = {a:Tap,b:Tap,now:int,allocA:int,allocB:int,x:int,y:int,cx:int,cy:int,event:str,actor:str,lookup:int,allowed:bool}
  var s: State
  pure val emptyTap = {phase:"free",generation:0,release:-60,grant:"minted",rules:false,token:""}
  pure val start = {a:emptyTap,b:emptyTap,now:0,allocA:0,allocB:0,x:0,y:0,cx:0,cy:0,event:"idle",actor:"",lookup:0,allowed:false}
  pure def clean(z:State): State = {...z,event:"idle",actor:"",lookup:0,allowed:false}
  pure def putTap(z:State,i:str,t:Tap): State = if(i=="a") {...z,a:t} else {...z,b:t}
  pure def getTap(z:State,i:str): Tap = if(i=="a") z.a else z.b
  pure def live(t:Tap,n:int): bool = t.phase=="active" and t.rules and t.grant=="bound" and n<120
  pure def closeTap(t:Tap,n:int): Tap = {...t,phase:"quarantined",rules:false,release:n,grant:if(t.grant=="bound") "revoked" else t.grant}
  pure def reboot(t:Tap,n:int,bug:str): Tap = if(Set("active","installing_rules","revoking").contains(t.phase))
    (if(bug=="restart" and t.phase=="active") {...closeTap(t,n),phase:"free"} else closeTap(t,n)) else t
  pure def advance(t:Tap,n:int): Tap = if(n>=120 and Set("minted","bound").contains(t.grant)) {...t,grant:"expired"} else t
  pure def bindOne(z:State,i:str,k:str,bug:str): Set[State] = {
    val t = getTap(z,i)
    val other = if(i=="a") z.b else z.a
    val used = if(k=="x") z.x else z.y
    val nextTap = {...t,phase:"installing_rules",grant:"bound",token:k,generation:if(bug=="reuse" and t.generation>0) t.generation else t.generation+1}
    val counted = if(i=="a") {...z,allocA:z.allocA+1} else {...z,allocB:z.allocB+1}
    val reserved = if(k=="x") {...counted,x:z.x+1} else {...counted,y:z.y+1}
    if(t.phase!="free" or z.now>=120) Set()
    else if(used==0 or (bug=="bind" and other.token==k and other.grant=="bound")) Set(putTap(reserved,i,nextTap))
    else if(other.token==k and other.grant=="bound") Set({...z,event:"duplicate",actor:i}) else Set()
  }
  pure def localMoves(z:State,i:str,bug:str): Set[State] = {
    val t = getTap(z,i)
    val failed = if(bug=="install") {...t,phase:"active"} else closeTap(t,z.now)
    val consumed = if(t.token=="x") {...z,cx:z.cx+1} else {...z,cy:z.cy+1}
    bindOne(z,i,"x",bug).union(bindOne(z,i,"y",bug))
    .union(if(t.phase=="installing_rules") Set(putTap({...z,event:"failed",actor:i},i,failed)) else Set())
    .union(if(t.phase=="installing_rules" and t.grant=="bound") Set(putTap(z,i,{...t,phase:"active",rules:true})) else Set())
    .union(if(t.phase=="active") Set(putTap(z,i,{...t,phase:"revoking"}),
      {...z,actor:i,lookup:t.generation,allowed:live(t,z.now)},
      {...z,actor:i,lookup:t.generation-1,allowed:bug=="egress" and live(t,z.now)}) else Set())
    .union(if(t.grant=="bound") Set(putTap(z,i,{...t,grant:"revoked"})) else Set())
    .union(if(live(t,z.now)) Set(putTap(consumed,i,{...t,grant:"consumed"})) else Set())
    .union(if(t.phase=="revoking") Set(putTap(z,i,closeTap(t,z.now))) else Set())
    .union(if(t.phase=="quarantined" and z.now>=t.release+60) Set(putTap(z,i,{...t,phase:"free"})) else Set())
  }
  pure def protocol(r:State,bug:str): Set[State] = {
    val z = clean(r)
    val n = z.now+60
    val active = if(z.a.phase=="active") "a" else if(z.b.phase=="active") "b" else ""
    Set(z,{...z,event:"restart",actor:active,a:reboot(z.a,z.now,bug),b:reboot(z.b,z.now,bug)})
    .union(if(n<=120) Set({...z,now:n,a:advance(z.a,n),b:advance(z.b,n)}) else Set())
    .union(localMoves(z,"a",bug)).union(localMoves(z,"b",bug))
  }
  pure def moves(z:State): Set[State] = protocol(z,"")
  action init = s' = start
  action runProtocol(bug:str): bool = { nondet n = protocol(s,bug).oneOf() s' = n }
  action step = runProtocol("")
  val taps = Set(s.a,s.b)
  val chosen = getTap(s,s.actor)
  val inv_quarantine_enforced = taps.forall(t=>t.phase=="quarantined" or s.now>=t.release+60)
  val inv_fail_closed_rule_install = taps.forall(t=>t.phase!="active" or t.rules)
  val inv_unique_grant_binding = s.x<=1 and s.y<=1 and s.cx<=s.x and s.cy<=s.y and (s.a.token=="" or s.a.token!=s.b.token)
  val inv_no_egress_without_live_grant = not(s.allowed) or (live(chosen,s.now) and chosen.generation==s.lookup)
  val inv_generation_monotonic = s.a.generation==s.allocA and s.b.generation==s.allocB
  val slotActive = taps.exists(t=>t.phase=="active")
  val installFailedClosed = s.event=="failed" and chosen.phase=="quarantined" and not(chosen.rules)
  val quarantineHeldAcrossRestart = s.event=="restart" and s.actor!="" and chosen.phase=="quarantined" and chosen.release==s.now
  val quarantineExpiredFreed = taps.exists(t=>t.phase=="free" and t.release>=0)
  val revokedDeniesEgress = s.actor!="" and chosen.phase=="active" and chosen.grant=="revoked" and not(s.allowed) and s.lookup==chosen.generation
  val crossSlotDuplicateRejected = s.event=="duplicate" and chosen.phase=="free"
  val reusedSlot = taps.exists(t=>t.generation==2)
  action buggyRestartStep = runProtocol("restart")
  action buggyInstallStep = runProtocol("install")
  action buggyBindStep = runProtocol("bind")
  action buggyAllowStep = runProtocol("egress")
  action buggyReuseStep = runProtocol("reuse")
}
