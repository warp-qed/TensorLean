import TensorLean.Exec.GroupRun
import TensorLean.Loop.Semiring
import TensorLean.Loop.Ranking

/-!
# Loop Recurrence Extractor & Coupled Multi-Variable Solver (`TensorLean.Loop.Recurrence`)

Analyzes `LoopSummaryStub`s produced by `GroupRun` and synthesizes closed-form loop invariants
(Paper §5.3):
- Recognizes induction variables (`k' = k + step`), `occ` counters, tiled reductions (`+`, `max`, `min`),
  coupled rescaling recurrences (`d' = a(k) * d + b(k)`), and memory overwrite streaming patterns.
- **Real Coupled Multi-Variable Substitution**: solves independent variables first in topological
  order (e.g., counters `i(k)`, row-max `m(k)` in online softmax) and **substitutes their closed
  forms** into dependent recurrences (`d(k)`, `O(k)`, memory addresses).
- **Exact Preservation of `init` and `mulCoeff`**: never drops `init` or non-unit `mulCoeff` when
  building `Fn3.reduce` / rescaled closed forms.
- **Loop Ranking Extraction (`synthesizeLoopRankings`)**: derives concrete `LoopRanking`
  functions from detected induction counters and exit conditions so `DLF` and online Z3 SMT check
  real termination obligations.
-/

namespace TensorLean.Loop

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Exec

/-- Closed-form invariant synthesized for a single state variable of a loop. -/
structure SynthesizedInvariant where
  varName    : String
  semiring   : SemiringKind
  closedForm : SymTerm
  /-- Optional register key `(tyCode, regIdx)` bound by this invariant. -/
  regKey     : Option RegKey := none
  /-- Whether dependent variables were substituted into this closed form. -/
  coupledSubstituted : Bool := false
  deriving Repr

/-- Complete synthesized loop summary (trip count + closed forms for all loop-carried state). -/
structure SolvedLoop where
  groupId     : Nat
  headerSite  : Nat
  tripCount   : Option SymTerm
  invariants  : List SynthesizedInvariant
  recurrences : List SemiringRecurrence
  ranking?    : Option LoopRanking := none
  deriving Repr

/-- Detect a constant-step additive or `max`/`min` recurrence on register `k`. -/
def detectLinearStep (k : RegKey) (initTerm stepTerm : SymTerm) : Option SemiringRecurrence :=
  match stepTerm with
  | .app2 (.ibin .add _) a b =>
    if symTermFastEq a initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := b }
    else if symTermFastEq b initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := a }
    else
      none
  | .app2 (.ibin .sub t) a b =>
    if symTermFastEq a initTerm then
      let negB := SymTerm.mk1 (.iun .neg t) b
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := negB }
    else
      none
  | .app2 (.fbin .max _ _) a b =>
    if symTermFastEq a initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .maxAdd, init := initTerm, mulCoeff := some (.const 0), addTerm := b }
    else if symTermFastEq b initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .maxAdd, init := initTerm, mulCoeff := some (.const 0), addTerm := a }
    else
      none
  | .app2 (.fbin .min _ _) a b =>
    if symTermFastEq a initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .minAdd, init := initTerm, mulCoeff := some (.const 0), addTerm := b }
    else if symTermFastEq b initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .minAdd, init := initTerm, mulCoeff := some (.const 0), addTerm := a }
    else
      none
  | .app2 (.fbin .add _ _) a b =>
    if symTermFastEq a initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := b }
    else if symTermFastEq b initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := a }
    else
      none
  | _ => none

/-- Check whether `t` depends on loop iteration variable `.iter depth` or `.bound depth`. -/
private def mentionsIter (depth : Nat) (t : SymTerm) : Bool :=
  t.mentions fun
    | .iter d => d == depth
    | .bound d => d == depth
    | _ => false

/-- Build an exact closed-form symbolic term at iteration `iterVar` for a recognized recurrence,
    preserving both `r.init` and `r.mulCoeff` (never dropping scaling factors or initial values). -/
def solveSingleRecurrence (iterVar : SymTerm) (r : SemiringRecurrence) (depth : Nat := 0) :
    SynthesizedInvariant :=
  let boundV : SymTerm := .var (.bound depth)
  let addAtBound := r.addTerm.replaceSubterm iterVar boundV
  let closed : SymTerm := match r.semiring with
    | .addMul =>
      match r.mulCoeff with
      | some (.const 1) =>
        if !mentionsIter depth r.addTerm then
          -- Loop-invariant step: `f(k) = init + k * step`
          SymTerm.mk2 (.zbin .add .int) r.init (SymTerm.mk2 (.zbin .mul .int) iterVar r.addTerm)
        else
          -- Iteration-varying additive reduction: `f(k) = init + ∑_{j=0}^{k-1} b(j)`
          let sumT := SymTerm.mk3 (.reduce .radd depth) (.const 0) iterVar addAtBound
          if r.init == .const 0 then sumT
          else SymTerm.mk2 (.real .add) r.init sumT
      | some coeff =>
        -- Coupled affine rescaling recurrence `f(k+1) = coeff(k) * f(k) + addTerm(k)`:
        -- `f(k) = (∏_{j=0}^{k-1} coeff(j)) * init + ∑_{i=0}^{k-1} (∏_{j=i+1}^{k-1} coeff(j)) * addTerm(i)`
        let coeffAtBound := coeff.replaceSubterm iterVar boundV
        let totalScale := SymTerm.mk3 (.reduce .rmul depth) (.const 0) iterVar coeffAtBound
        let suffixScale := SymTerm.mk3 (.reduce .rmul (depth + 1))
          (SymTerm.mk2 (.zbin .add .int) boundV (.const 1)) iterVar
          (coeff.replaceSubterm iterVar (.var (.bound (depth + 1))))
        let weightedAdd := SymTerm.mk3 (.reduce .radd depth) (.const 0) iterVar
          (SymTerm.mk2 (.real .mul) suffixScale addAtBound)
        if r.init == .const 0 then weightedAdd
        else SymTerm.mk2 (.real .add) (SymTerm.mk2 (.real .mul) totalScale r.init) weightedAdd
      | none =>
        SymTerm.mk3 (.reduce .radd depth) (.const 0) iterVar addAtBound
    | .maxAdd =>
      let maxT := SymTerm.mk3 (.reduce .rmax depth) (.const 0) iterVar addAtBound
      SymTerm.mk2 (.real .max) r.init maxT
    | .minAdd =>
      let minT := SymTerm.mk3 (.reduce .rmin depth) (.const 0) iterVar addAtBound
      SymTerm.mk2 (.real .min) r.init minT
    | .overwrite =>
      r.addTerm
  { varName := r.name
    semiring := r.semiring
    closedForm := closed }

/-- Topologically sort recurrences by their dependency names (solving `m` and counters before `d`/`O`). -/
def topoOrderRecurrences (recs : List SemiringRecurrence) : List SemiringRecurrence :=
  let rec go (fuel : Nat) (done : List SemiringRecurrence) (rem : List SemiringRecurrence) : List SemiringRecurrence :=
    match fuel, rem with
    | 0, _ => done ++ rem
    | _, [] => done
    | f + 1, _ =>
      let doneNames := done.map (·.name)
      let (ready, waiting) := rem.partition fun r => r.deps.all (doneNames.contains ·)
      if ready.isEmpty then done ++ rem
      else go f (done ++ ready) waiting
  go (recs.length + 1) [] recs

/-- Detect a coupled rescaling recurrence `d' = scale * d + tileSum` (e.g., online softmax `d(k+1)`
    depending on `m(k)` and `m(k+1)`), or an `fma` accumulation `d' = a * d + b`. -/
def detectCoupledRecurrence (k : RegKey) (initTerm stepTerm : SymTerm) (knownVars : List String) :
    Option SemiringRecurrence :=
  match stepTerm with
  | .app3 (.ffma _ _) a b c =>
    if symTermFastEq a initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some b, addTerm := c, deps := knownVars }
    else if symTermFastEq b initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some a, addTerm := c, deps := knownVars }
    else if symTermFastEq c initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some (.const 1), addTerm := SymTerm.mk2 (.fbin .mul {} .f32) a b, deps := knownVars }
    else none
  | .app2 (.fbin .add _ _) (.app2 (.fbin .mul _ _) scale prev) addend =>
    if symTermFastEq prev initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some scale, addTerm := addend, deps := knownVars }
    else if symTermFastEq scale initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some prev, addTerm := addend, deps := knownVars }
    else none
  | _ => none

/-- Extract streaming memory-overwrite recurrences (`SemiringKind.overwrite`) from loop body writes. -/
def detectOverwriteRecurrences (bodyEvents : List TensorLean.IR.SymEvent) : List SemiringRecurrence :=
  bodyEvents.filterMap fun ev =>
    match ev.kind with
    | .memWrite sp addr _ val _ _ =>
      some { name := s!"mem_{reprStr sp}_site_{ev.site}", semiring := .overwrite,
             init := addr, mulCoeff := none, addTerm := val, deps := [] }
    | .tmaLoad dst tmap _ _ _ =>
      some { name := s!"tma_smem_site_{ev.site}", semiring := .overwrite,
             init := dst, mulCoeff := none, addTerm := tmap, deps := [] }
    | _ => none

/-- Apply all previously solved recurrence substitutions `(initTerm ↦ closedForm)` to `t`. -/
private def applySolvedSubst (subst : List (SymTerm × SymTerm)) (t : SymTerm) : SymTerm × Bool :=
  subst.foldl (init := (t, false)) fun (cur, changed) (src, dst) =>
    if src == dst then (cur, changed)
    else
      let next := cur.replaceSubterm src dst
      (next, changed || next != cur)

/-- Extract a concrete `LoopRanking` function from a `LoopSummaryStub` and its detected linear
    counters when `exitCond` bounds a monotonic counter (`c < bound`, `c ≤ bound`, `c > lo`, `c ≥ lo`). -/
def synthesizeLoopRanking (stub : LoopSummaryStub) (linearRecs : List (RegKey × SemiringRecurrence)) :
    Option LoopRanking :=
  let unwrapCond : SymTerm → SymTerm
    | .app1 .pnot x => x
    | x => x
  let extractConst : SymTerm → Option Int
    | .const z => some z
    | .app1 (.iun .neg _) (.const z) => some (-z)
    | _ => none
  let cond := unwrapCond stub.exitCond
  linearRecs.findSome? fun (_, r) =>
    match extractConst r.addTerm with
    | some step =>
      if step == 0 then none
      else
        -- Upward counter (`step > 0`) bounded by `bound`: rank = `bound - counter`, step = `rank - step`
        match cond with
        | .app2 (.setp cmp _) lhs rhs | .app2 (.zcmp cmp) lhs rhs =>
          if step > 0 && (cmp == .lt || cmp == .le) then
            let rankExpr := SymTerm.mk2 (.zbin .sub .int) rhs lhs
            let nextRank := SymTerm.mk2 (.zbin .sub .int) rankExpr (.const step)
            some { headerSite := stub.headerSite, source := .synthesizedTile,
                   loopCond := stub.exitCond, rankCurr := rankExpr, rankNext := nextRank }
          else if step < 0 && (cmp == .gt || cmp == .ge) then
            let rankExpr := SymTerm.mk2 (.zbin .sub .int) lhs rhs
            let nextRank := SymTerm.mk2 (.zbin .add .int) rankExpr (.const step)
            some { headerSite := stub.headerSite, source := .synthesizedTile,
                   loopCond := stub.exitCond, rankCurr := rankExpr, rankNext := nextRank }
          else none
        | _ => none
    | none => none

/-- Extract and solve recurrences (linear, max/min, coupled rescaling with real closed-form
    substitution, memory overwrite, and termination ranking) from a `LoopSummaryStub`. -/
def solveLoop (stub : LoopSummaryStub) (depth : Nat := 0) : SolvedLoop := Id.run do
  let iterVar : SymTerm := .var (.iter depth)
  let linearDetected : List (RegKey × SemiringRecurrence) :=
    stub.stepRegs.map.toList.filterMap fun (k, stepVal) =>
      let initVal := stub.entryRegs.map.getD k (.var (.initReg k.1 k.2))
      if symTermFastEq stepVal initVal then none
      else (detectLinearStep k initVal stepVal).map (k, ·)
  let linearNames := linearDetected.map (·.2.name)
  let coupledDetected : List (RegKey × SemiringRecurrence) :=
    stub.stepRegs.map.toList.filterMap fun (k, stepVal) =>
      let initVal := stub.entryRegs.map.getD k (.var (.initReg k.1 k.2))
      if symTermFastEq stepVal initVal || linearDetected.any (·.1 == k) then none
      else (detectCoupledRecurrence k initVal stepVal linearNames).map (k, ·)
  let allRegDetected := linearDetected ++ coupledDetected
  let memRecs := detectOverwriteRecurrences stub.bodyEvents
  let ordered := topoOrderRecurrences ((allRegDetected.map (·.2)) ++ memRecs)

  -- Solve in topological order, substituting previously solved variables' closed forms
  -- into every dependent recurrence (`mulCoeff` and `addTerm`)!
  let mut solvedSubst : List (SymTerm × SymTerm) := []
  let mut invs : List SynthesizedInvariant := []
  for r in ordered do
    let (addSub, ch1) := applySolvedSubst solvedSubst r.addTerm
    let (mulSub?, ch2) := match r.mulCoeff with
      | none => (none, false)
      | some mc =>
        let (mc', c) := applySolvedSubst solvedSubst mc
        (some mc', c)
    let rSubst : SemiringRecurrence := { r with mulCoeff := mulSub?, addTerm := addSub }
    let base := solveSingleRecurrence iterVar rSubst depth
    let regKey := (allRegDetected.find? fun (_, rec_) => rec_.name == r.name).map (·.1)
    let inv : SynthesizedInvariant := {
      base with
      regKey := regKey
      coupledSubstituted := ch1 || ch2
    }
    invs := invs ++ [inv]
    if r.semiring != .overwrite then
      solvedSubst := solvedSubst ++ [(r.init, inv.closedForm)]

  let ranking? := synthesizeLoopRanking stub linearDetected
  return {
    groupId := stub.groupId
    headerSite := stub.headerSite
    tripCount := none
    invariants := invs
    recurrences := ordered
    ranking? := ranking?
  }

end TensorLean.Loop
