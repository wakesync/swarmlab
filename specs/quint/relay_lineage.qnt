// covered_files: src/swarmlab/core/relay.py, tests/test_relay_itf.py
// last_checked_digest: 15067978982f63f7bea5d5ba6898949f08299caab49d62408309332c7c6741cf
// Maximize, base 7, problem 1, floor 2, noise delta 1. Digest abstracted by pair.
module relay_lineage {
 type Candidate = {id:int,pass:bool,secure:bool,evidence:int,problem:int,base:int}
 pure val empty = {id:0,pass:false,secure:false,evidence:0,problem:0,base:0}
 pure def trusted(c:Candidate):bool = c.pass and c.secure and c.evidence >= 2 and c.problem == 1 and c.base == 7
 pure val min_delta = 1
 pure val quorum = 3
 var s: {previous:int,sampleCount:int,board:bool,inputFault:int,inputGain:int,inputMode:int,
   best:Candidate,seed:Candidate,score:int,old:int,ledger:int,prior:int,reset:bool,
   parent:int,digest:List[int],patchBase:int,code:bool,prose:bool,stalls:int,tier:int,
   partial:int,final:bool,redraw:bool,refused:bool}
 action init = s' = {previous:0,sampleCount:0,board:false,inputFault:0,inputGain:0,inputMode:0,
   best:empty,seed:empty,score:0,old:0,ledger:0,prior:0,reset:false,
   parent:0,digest:List(7,0),patchBase:7,code:true,prose:false,stalls:0,tier:9,
   partial:0,final:false,redraw:false,refused:false}
 action step = {
  nondet fault = 0.to(12).oneOf()
  nondet gain = (-1).to(3).oneOf()
  nondet mode = 0.to(2).oneOf()
  advance(fault,gain,mode)
 }
 action advance(fault:int,gain:int,mode:int):bool = leg(fault,gain,mode,true)
 // Modes: code, code+summary, none. Faults 1..5 deny trust; 6 is a referee reset.
 // 7 interrupts a quorum after two samples. 11 asks to stop one there. The stop is
 // recorded only if both samples lost (they score gain and gain+1). 12 submits the
 // patch of the last partial batch again. Only a recorded stop makes that final.
 action leg(fault:int,gain:int,mode:int,honorStop:bool):bool = {
  val offered = if (mode == 2) empty else s.best
  val digest = List(7,if(fault==8) -1 else offered.id)
  val parent = if(fault==9) -1 else offered.id
  val valid = digest==List(7,offered.id) and parent==offered.id
  val seed = if(valid) offered else empty
  val sampleCount = if(fault==7 or fault==11) 2 else 3
  val redraw = fault==12 and s.partial>0
  val refused = redraw and s.final
  val c = {id:s.ledger+1,pass:fault!=1,secure:fault!=2,evidence:if(fault==3) 1 else 2,
   problem:if(fault==4) 2 else 1,base:if(fault==5) 8 else 7}
  val win = fault != 6 and trusted(c) and gain > min_delta and sampleCount >= quorum
   and not(refused and honorStop)
  s' = {previous:s.best.id,sampleCount:sampleCount,board:mode==1,inputFault:fault,inputGain:gain,inputMode:mode,
   best:if(win) c else s.best,seed:seed,score:if(win) s.score+gain else s.score,old:s.score,
   ledger:if(fault==6) s.ledger else c.id,prior:s.ledger,reset:fault==6,parent:if(valid) parent else 0,
   digest:if(valid) digest else List(7,0),patchBase:if(seed.id==0) 7 else seed.base,code:mode==0,prose:mode==1 and seed.id>0,
   stalls:if(win) 0 else s.stalls+1,tier:if(s.stalls==0) 9 else if(s.stalls==1) 5 else 2,
   partial:if(sampleCount<quorum) c.id else if(redraw) 0 else s.partial,
   final:if(sampleCount<quorum) fault==11 and gain+1<=min_delta else if(redraw) false else s.final,
   redraw:redraw,refused:refused}
 }
 val inv_seed_trusted_promoted = s.seed.id == 0 or (trusted(s.seed) and s.seed.id==s.previous)
 val inv_seed_digest_matches = s.digest == List(7,s.seed.id)
 val inv_handoff_no_prose = s.inputMode==1 or not(s.prose or s.board)
 val inv_parent_matches_seed = s.parent == s.seed.id and (s.parent==0 or s.parent<=s.prior)
 val inv_cumulative_base = s.patchBase == 7
 val inv_ledger_monotone = s.ledger>=s.prior and (not(s.reset) or s.ledger==s.prior)
 val inv_frontier_monotone = if(s.best.id==s.previous) s.score==s.old else (s.score>s.old+min_delta and s.sampleCount>=quorum and trusted(s.best))
 val inv_stop_is_final = not(s.refused) or (s.score==s.old and s.best.id==s.previous)
 val promoted = s.score>s.old
 val stopRecorded = s.partial>0 and s.final
 val redrawRefused = s.refused and s.inputGain>1
 val interruptedRetryWon = s.redraw and not(s.refused) and s.score>s.old
 val rejectedQuorum = s.sampleCount==2 and s.inputGain>1 and s.score==s.old
 val notesRead = s.board and s.prose
 action buggySeedStep = s' = { ...s, seed: { ...s.seed, id:1 }, digest:List(7,1), parent:1, prior:1, ledger:1 }
 action buggyDigestStep = s' = { ...s, digest:List(7,1) }
 action buggyProseStep = s' = { ...s, prose:true }
 action buggyParentStep = s' = { ...s, parent:1 }
 action buggyBaseStep = s' = { ...s, patchBase:8 }
 action buggyLedgerStep = s' = { ...s, prior:1 }
 action buggyFrontierStep = s' = { ...s, score:1 }
 action buggyRedrawStep = {
  nondet fault = 0.to(12).oneOf()
  nondet gain = (-1).to(3).oneOf()
  nondet mode = 0.to(2).oneOf()
  leg(fault,gain,mode,false)
 }
 val safety = inv_seed_trusted_promoted and inv_seed_digest_matches and inv_handoff_no_prose and inv_parent_matches_seed and inv_cumulative_base and inv_ledger_monotone and inv_frontier_monotone and inv_stop_is_final
}
