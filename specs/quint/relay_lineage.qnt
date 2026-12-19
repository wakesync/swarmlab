// covered_files: src/swarmlab/core/relay.py, tests/test_relay_itf.py
// last_checked_digest: a917fcb25288e400a22c9b2d2bc61ad59cc231942c5f6ff20f6543fcf7594776
// Maximize, base 7, problem 1, floor 2, noise delta 1. Digest abstracted by pair.
module relay_lineage {
 type Candidate = {id:int,pass:bool,secure:bool,evidence:int,problem:int,base:int}
 pure val empty = {id:0,pass:false,secure:false,evidence:0,problem:0,base:0}
 pure def trusted(c:Candidate):bool = c.pass and c.secure and c.evidence >= 2 and c.problem == 1 and c.base == 7
 var s: {inputFault:int,inputGain:int,inputMode:int,
   best:Candidate,seed:Candidate,score:int,old:int,ledger:int,prior:int,reset:bool,
   parent:int,digest:List[int],patchBase:int,code:bool,prose:bool,stalls:int,tier:int}
 action init = s' = {inputFault:0,inputGain:0,inputMode:0,
   best:empty,seed:empty,score:0,old:0,ledger:0,prior:0,reset:false,
   parent:0,digest:List(7,0),patchBase:7,code:true,prose:false,stalls:0,tier:9}
 action step = {
  nondet fault = 0.to(10).oneOf()
  nondet gain = (-1).to(3).oneOf()
  nondet mode = 0.to(2).oneOf()
  advance(fault,gain,mode)
 }
 // Modes: code, code+summary, none. Faults 1..5 deny trust; 6 is a referee reset.
 action advance(fault:int,gain:int,mode:int):bool = {
  val seed = if (mode == 2) empty else s.best
  val c = {id:s.ledger+1,pass:fault!=1,secure:fault!=2,evidence:if(fault==3) 1 else 2,
   problem:if(fault==4) 2 else 1,base:if(fault==5) 8 else 7}
  val win = fault != 6 and trusted(c) and gain > 1
  s' = {inputFault:fault,inputGain:gain,inputMode:mode,
   best:if(win) c else s.best,seed:seed,score:if(win) s.score+gain else s.score,old:s.score,
   ledger:if(fault==6) s.ledger else c.id,prior:s.ledger,reset:fault==6,parent:seed.id,
   digest:List(7,seed.id),patchBase:7,code:mode==0,prose:mode==1 and seed.id>0,
   stalls:if(win) 0 else s.stalls+1,tier:if(s.stalls==0) 9 else if(s.stalls==1) 5 else 2}
 }
 val R1 = s.seed.id == 0 or trusted(s.seed)
 val R2 = s.digest == List(7,s.seed.id)
 val R3 = not(s.code and s.prose)
 val R4 = s.score == s.old or s.score > s.old+1
 val R5 = s.reset or (s.patchBase == 7 and s.parent == s.seed.id and (s.parent==0 or s.parent<s.ledger))
 val R6 = not(s.reset) or s.ledger == s.prior
 val safety = R1 and R2 and R3 and R4 and R5 and R6
}
