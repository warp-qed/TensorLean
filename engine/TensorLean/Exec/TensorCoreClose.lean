import PtxSem.Symbolic.SymTerm
import PtxSem.Symbolic.SymRegs
import TensorLean.Exec.GroupRun
import TensorLean.Exec.LoopClose
import TensorLean.Loop.Semiring

/-!
# Generic TensorCore (`wgmma` / `tcgen05.mma` / `mma.sync`) & Online-Softmax Loop Closer (`TensorLean.Exec.TensorCoreClose`)

Closes arbitrary Hopper (`wgmma.mma_async`), Blackwell (`tcgen05.mma` + `tcgen05.ld`), and Ampere
(`mma.sync`) tiled matrix-multiply-accumulate loops and coupled online-softmax recurrences into
canonical upstream `PtxSem.Symbolic.SymTerm` forms (TensorLean Paper §5.3, §6):
1. **MMA Chain Extraction (`extractMmaAccumChain`)**:
   - Unwinds arbitrary chains of `Fn2.mmaAcc (Fn2.mmaAcc ... init dot_0) dot_1 ...` (including
     `selp scaleD (mmaAcc acc dot) (mmaAcc 0 dot)` produced by `SymRegs.step` on `.wgmma` and
     `.mmaSync`) inside a loop body.
   - Folds each loop-carried MMA accumulator over `0 .. trips` into upstream's exact
     `SymTerm.mk2 .mmaAcc init (SymTerm.mk3 (.reduce .msum depth) 0 trips combinedDot)`
     (directly compatible with `Reconstruct.Numerics.Core.dotPairs` and
     `GemmReplay`/`BwdReplay`/`Sm100Replay`).
2. **Blackwell `tcgen05` TMEM Accumulation Detection (`extractTcMmaTiles`)**:
   - Collects every `.tcMmaIssue (dAddr, bDesc, iDesc)` inside loop bodies and pairs them with
     downstream `tcgen05.ld` (`Var.memRead site j`) consumers.
3. **Coupled Online-Softmax Rescaling Cocycle (`detectOnlineSoftmaxLoop`)**:
   - Recognizes coupled `(m_new = max(m, tileMax), scale = exp(m - m_new), l_new = scale * l + tileSum,
     O_new = scale * O + tilePV)` recurrences, linking directly to `Loop.cocycle_rescaling_invariant`.
-/

namespace TensorLean.Exec

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Loop

/-- Closed-form TensorCore accumulator for one loop-carried MMA register. -/
structure ClosedMmaAccum where
  regKey      : RegKey
  init        : SymTerm
  dotTerms    : List SymTerm
  closedTerm  : SymTerm
  isGuardedD  : Bool := false
  deriving Repr

/-- Detected Blackwell `tcgen05.mma` tile accumulation inside a loop. -/
structure ClosedTcMmaTile where
  site        : Nat
  dAddr       : SymTerm
  bDesc       : SymTerm
  iDesc       : SymTerm
  loopDepth   : Nat
  deriving Repr

/-- Detected coupled online-softmax `(max, rowSum, output)` cocycle in a loop. -/
structure OnlineSoftmaxCocycle where
  headerSite  : Nat
  maxRegs     : List RegKey
  rescaledRegs : List RegKey
  mmaRegs     : List RegKey
  deriving Repr

/-- Aggregated TensorCore loop closing summary across a kernel. -/
structure TensorCoreSummary where
  mmaAccums    : List ClosedMmaAccum
  tcMmaTiles   : List ClosedTcMmaTile
  softCocycles : List OnlineSoftmaxCocycle
  tileK        : Nat := 16
  hasWgmma     : Bool := false
  hasTcgen05   : Bool := false
  deriving Repr

/-- Check whether `needle` occurs anywhere inside `haystack` (bounded depth). -/
private def termContains (needle : SymTerm) : Nat → SymTerm → Bool
  | 0, t => symTermFastEq t needle
  | n + 1, t =>
    if symTermFastEq t needle then true
    else match t with
      | .app1 _ a => termContains needle n a
      | .app2 _ a b => termContains needle n a || termContains needle n b
      | .app3 _ a b c => termContains needle n a || termContains needle n b || termContains needle n c
      | _ => false

/-- Check whether a `SymTerm` contains a floating-point `ex2` exponential or `max` op (bounded depth). -/
private def termHasOp (check : SymTerm → Bool) : Nat → SymTerm → Bool
  | 0, t => check t
  | n + 1, t =>
    if check t then true
    else match t with
      | .app1 _ a => termHasOp check n a
      | .app2 _ a b => termHasOp check n a || termHasOp check n b
      | .app3 _ a b c => termHasOp check n a || termHasOp check n b || termHasOp check n c
      | _ => false

/-- Check whether `t` is a nested `fbin .max` tree containing `initVal`. -/
private def isMaxChainOver (initVal : SymTerm) : Nat → SymTerm → Bool
  | 0, _ => false
  | n + 1, .app2 (.fbin .max _ _) a b =>
    symTermFastEq a initVal || symTermFastEq b initVal || isMaxChainOver initVal n a || isMaxChainOver initVal n b
  | n + 1, .app3 .selp _ a b =>
    isMaxChainOver initVal n a || isMaxChainOver initVal n b
  | _, _ => false

/-- Detect whether a `LoopSummaryStub` carries a coupled online-softmax rescaling cocycle:
    either (a) explicit nested `fbin.max` accumulator + coupled `ffma`/`mul`/`mmaAcc`, OR
    (b) Hopper/Blackwell forward-attention pattern: `fbin .max` + `fun1 .ex2` + (`wgmma` or `ffma`)
    inside the loop body. -/
def detectOnlineSoftmaxCocycle (stub : LoopSummaryStub) (mmaRegs : List RegKey) :
    Option OnlineSoftmaxCocycle :=
  let maxRegs : List RegKey := stub.stepRegs.map.toList.filterMap fun (k, sv) =>
    let iv := stub.entryRegs.map.getD k (.var (.initReg k.1 k.2))
    if isMaxChainOver iv 64 sv then some k else none
  let hasMaxOp := !maxRegs.isEmpty || stub.stepRegs.map.toList.any fun (_, sv) =>
    termHasOp (fun | .app2 (.fbin .max _ _) _ _ => true | _ => false) 16 sv
  let hasEx2Op := stub.stepRegs.map.toList.any fun (_, sv) =>
    termHasOp (fun | .app1 (.fun1 .ex2 _ _) _ => true | _ => false) 16 sv
  let rescaledRegs : List RegKey := stub.stepRegs.map.toList.filterMap fun (k, sv) =>
    let iv := stub.entryRegs.map.getD k (.var (.initReg k.1 k.2))
    match sv with
    | .app3 (.ffma _ _) a b _ => if termContains iv 8 a || termContains iv 8 b then some k else none
    | .app2 (.fbin .add _ _) (.app2 (.fbin .mul _ _) a b) _ => if termContains iv 8 a || termContains iv 8 b then some k else none
    | .app2 (.fbin .mul _ _) a b => if termContains iv 8 a || termContains iv 8 b then some k else none
    | _ => none
  let hasWgmmaEv := stub.bodyEvents.any fun ev =>
    match ev.kind with | .wgmmaIssue .. | .tcMmaIssue .. => true | _ => false
  if (!maxRegs.isEmpty && (!rescaledRegs.isEmpty || !mmaRegs.isEmpty)) ||
     (hasMaxOp && hasEx2Op && (!rescaledRegs.isEmpty || !mmaRegs.isEmpty || hasWgmmaEv)) then
    some { headerSite := stub.headerSite, maxRegs := maxRegs,
           rescaledRegs := rescaledRegs, mmaRegs := mmaRegs }
  else none

/-- Construct the canonical upstream online-softmax telescoping quotient product `SymTerm`
    for a rescaled accumulator over tiles `j ∈ [0, N)`:
    `∑ j ∈ [0, N), tileTerm(j) * ∏ k ∈ [j + 1, N), exp(scale * car(tid, k)) / exp(scale * car(tid, k + 1))`
    matching `Reconstruct.CertRules.finset_prod_Ico_div_telescope`. -/
def mkOnlineSoftmaxTelescopingTerm (site regCls regIdx outerDepth innerDepth : Nat)
    (trips scale tileTerm : SymTerm) : SymTerm :=
  let jv : SymTerm := .var (.bound outerDepth)
  let kv : SymTerm := .var (.bound innerDepth)
  let kPlus1 : SymTerm := SymTerm.mk2 (.zbin .add .int) kv (.const 1)
  let jPlus1 : SymTerm := SymTerm.mk2 (.zbin .add .int) jv (.const 1)
  let carAt (idx : SymTerm) : SymTerm :=
    SymTerm.mk2 (.carried site regCls regIdx) (.var .tid) idx
  let expScaled (idx : SymTerm) : SymTerm :=
    SymTerm.mk1 (.real .exp) (SymTerm.mk2 (.real .mul) scale (carAt idx))
  let ratio : SymTerm := SymTerm.mk2 (.real .div) (expScaled kv) (expScaled kPlus1)
  let prodRescale : SymTerm := SymTerm.mk3 (.reduce .rmul innerDepth) jPlus1 trips ratio
  let weighted : SymTerm := SymTerm.mk2 (.real .mul) tileTerm prodRescale
  SymTerm.mk3 (.reduce .radd outerDepth) (.const 0) trips weighted

/-- Extract the hardware K-tile width (`tileK`, e.g. `16`, `32`) from observed `wgmma`/`tcgen05`
    instructions across `allEvents`. Defaults to `16` (standard Hopper/Blackwell BF16/FP16 K-atom). -/
def inferMmaTileK (allEvents : List SymEvent) : Nat :=
  let fromWgmma := allEvents.findSome? fun ev =>
    match ev.kind with
    | .wgmmaIssue _ shape .. => if shape.k > 0 then some shape.k else none
    | _ => none
  fromWgmma.getD 16

/-- Unwind a nested chain of `Fn2.mmaAcc` (including predicated `selp` merges and `scaleD` resets)
    into `(baseAcc, dotList, isGuarded)`. Bounded by `fuel` for large shared DAGs. -/
def unwindMmaAccChain (t : SymTerm) (fuel : Nat := 48) : Option (SymTerm × List SymTerm × Bool) :=
  match fuel with
  | 0 => none
  | f' + 1 =>
    match t with
    | .app2 .mmaAcc acc dot =>
      match unwindMmaAccChain acc f' with
      | some (base, prevDots, gd) => some (base, prevDots ++ [dot], gd)
      | none => some (acc, [dot], false)
    | .app3 .selp _ (.app2 .mmaAcc acc dot) (.app2 .mmaAcc (.const 0) dot') =>
      if dot == dot' then
        match unwindMmaAccChain acc f' with
        | some (base, prevDots, _) => some (base, prevDots ++ [dot], true)
        | none => some (acc, [dot], true)
      else none
    | .app3 .selp _ a b =>
      match unwindMmaAccChain a f' with
      | some (base, dots, _) => some (base, dots, true)
      | none =>
        match unwindMmaAccChain b f' with
        | some (base, dots, _) => some (base, dots, true)
        | none => none
    | _ => none

/-- Combine multiple per-iteration `mmaAcc` dot terms `[d_0, d_1, ...]` with `Fn2.mmaSum`. -/
def combineMmaDots : List SymTerm → SymTerm
  | [] => .const 0
  | [d] => d
  | d :: ds => ds.foldl (fun acc x => SymTerm.mk2 .mmaSum acc x) d

/-- Close all `wgmma` / `mma.sync` loop-carried `Fn2.mmaAcc` accumulators in a `LoopSummaryStub`
    into `Fn2.mmaAcc init (Fn3.reduce .msum depth 0 trips combinedDot)` (also recognizes rescaled
    online-softmax accumulators `mmaAcc (scale * init) dots` and per-tile zero-reset `mmaAcc 0 dots`). -/
def closeMmaLoopStub (stub : LoopSummaryStub) (depth : Nat)
    (counters : List AffineCounter) (tripCount : Option SymTerm) : List ClosedMmaAccum :=
  let trips := tripCount.getD (.var (.ctaTrips stub.headerSite))
  stub.stepRegs.map.toList.filterMap fun (k, stepVal) =>
    let initVal := stub.entryRegs.map.getD k (.var (.initReg k.1 k.2))
    if stepVal == initVal then none
    else
      match unwindMmaAccChain stepVal with
      | some (base, dots, isGd) =>
        let validBase := base == initVal || termContains initVal 16 base || base == .const 0
        if validBase && !dots.isEmpty then
          let paramDots := dots.map (parameterizeBodyByIter depth counters)
          let bodyDot := combineMmaDots paramDots
          let msum := SymTerm.mk3 (.reduce .msum depth) (.const 0) trips bodyDot
          let closed := SymTerm.mk2 .mmaAcc base msum
          some { regKey := k, init := base, dotTerms := paramDots,
                 closedTerm := closed, isGuardedD := isGd }
        else none
      | none => none

/-- Analyze all loops and events across a kernel to produce a `TensorCoreSummary`. -/
def summarizeTensorCoreLoops (allEvents : List SymEvent) (allLoops : List LoopSummaryStub)
    (closedLoops : List ClosedLoop) : TensorCoreSummary := Id.run do
  let mut accums : Array ClosedMmaAccum := #[]
  let mut cocycles : Array OnlineSoftmaxCocycle := #[]
  for (stub, cl) in allLoops.zip closedLoops do
    let mmas := closeMmaLoopStub stub cl.depth cl.counters cl.tripCount
    for m in mmas do
      accums := accums.push m
    if let some cc := detectOnlineSoftmaxCocycle stub (mmas.map (·.regKey)) then
      cocycles := cocycles.push cc
  let tcTiles : List ClosedTcMmaTile := allEvents.filterMap fun ev =>
    match ev.kind with
    | .tcMmaIssue dAddr bDesc iDesc .. =>
      some { site := ev.site, dAddr := dAddr, bDesc := bDesc, iDesc := iDesc, loopDepth := ev.loopDepth }
    | _ => none
  let hasWgmma := !accums.isEmpty || allEvents.any fun ev =>
    match ev.kind with | .wgmmaIssue .. | .wgmmaCommit .. | .wgmmaWait .. => true | _ => false
  let hasTcgen05 := !tcTiles.isEmpty || allEvents.any fun ev =>
    match ev.kind with | .tcMmaIssue .. | .tcCommit .. | .tcWait .. => true | _ => false
  pure {
    mmaAccums := accums.toList
    tcMmaTiles := tcTiles
    softCocycles := cocycles.toList
    tileK := inferMmaTileK allEvents
    hasWgmma := hasWgmma
    hasTcgen05 := hasTcgen05
  }

end TensorLean.Exec
