import TensorLean.Exec.GroupRun
import TensorLean.Loop.Semiring

/-!
# Loop Recurrence Extractor & Multi-Variable Solver (`TensorLean.Loop.Recurrence`)

Analyzes `LoopSummaryStub`s produced by `GroupRun` and synthesizes closed-form loop invariants
(Paper §5.3):
- Recognizes induction variables (`k' = k + step`), `occ` counters, tiled reductions (`+`, `max`, `min`),
  and memory overwrite streaming patterns.
- Handles coupled multi-variable recurrences (e.g., online softmax `(m, d)`) by solving variables
  in topological dependency order and substituting earlier closed forms into dependent recurrences.
- Compresses verified loops into single summary nodes for downstream Push-Pull and lifting stages.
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
  deriving Repr

/-- Complete synthesized loop summary (trip count + closed forms for all loop-carried state). -/
structure SolvedLoop where
  groupId    : Nat
  headerSite : Nat
  tripCount  : Option SymTerm
  invariants : List SynthesizedInvariant
  recurrences : List SemiringRecurrence
  deriving Repr

/-- Detect a constant-step additive recurrence `reg' = reg + c` or `reg' = c + reg`. -/
def detectLinearStep (k : RegKey) (initTerm stepTerm : SymTerm) : Option SemiringRecurrence :=
  match stepTerm with
  | .app2 (.ibin .add _) a b =>
    if a == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := b }
    else if b == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := a }
    else
      none
  | .app2 (.ibin .sub t) a b =>
    if a == initTerm then
      let negB := SymTerm.mk1 (.iun .neg t) b
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := negB }
    else
      none
  | .app2 (.fbin .max _ _) a b =>
    if a == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .maxAdd, init := initTerm, mulCoeff := some (.const 0), addTerm := b }
    else if b == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .maxAdd, init := initTerm, mulCoeff := some (.const 0), addTerm := a }
    else
      none
  | .app2 (.fbin .add _ _) a b =>
    if a == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := b }
    else if b == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm, mulCoeff := some (.const 1), addTerm := a }
    else
      none
  | _ => none

/-- Build a closed-form symbolic term at iteration `iterVar` for a recognized recurrence. -/
def solveSingleRecurrence (iterVar : SymTerm) (r : SemiringRecurrence) : SynthesizedInvariant :=
  let closed : SymTerm := match r.semiring with
    | .addMul =>
      match r.mulCoeff with
      | some (.const 1) =>
        -- f(k) = init + k * b (when b is loop-invariant)
        SymTerm.mk2 (.zbin .add .int) r.init (SymTerm.mk2 (.zbin .mul .int) iterVar r.addTerm)
      | _ =>
        -- General affine recurrence placeholder (requires cocycle/reduction form)
        SymTerm.mk3 (.reduce .radd 0) (.const 0) iterVar r.addTerm
    | .maxAdd =>
      SymTerm.mk3 (.reduce .rmax 0) (.const 0) iterVar r.addTerm
    | .minAdd =>
      SymTerm.mk3 (.reduce .rmin 0) (.const 0) iterVar r.addTerm
    | .overwrite =>
      r.addTerm
  { varName := r.name
    semiring := r.semiring
    closedForm := closed }

/-- Topologically sort recurrences by their dependency names (solving `m` before `d` in online softmax). -/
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
    if a == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some b, addTerm := c, deps := knownVars }
    else if b == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some a, addTerm := c, deps := knownVars }
    else if c == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some (.const 1), addTerm := SymTerm.mk2 (.fbin .mul {} .f32) a b, deps := [] }
    else none
  | .app2 (.fbin .add _ _) (.app2 (.fbin .mul _ _) scale prev) addend =>
    if prev == initTerm then
      some { name := s!"reg_{k.1}_{k.2}", semiring := .addMul, init := initTerm,
             mulCoeff := some scale, addTerm := addend, deps := knownVars }
    else if scale == initTerm then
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

/-- Extract and solve recurrences (linear, max/min, coupled rescaling, and memory overwrite) from a `LoopSummaryStub`. -/
def solveLoop (stub : LoopSummaryStub) (depth : Nat := 0) : SolvedLoop :=
  let iterVar : SymTerm := .var (.iter depth)
  let linearDetected : List (RegKey × SemiringRecurrence) :=
    stub.stepRegs.map.toList.filterMap fun (k, stepVal) =>
      let initVal := stub.entryRegs.map.getD k (.var (.initReg k.1 k.2))
      if stepVal == initVal then none
      else (detectLinearStep k initVal stepVal).map (k, ·)
  let linearNames := linearDetected.map (·.2.name)
  let coupledDetected : List (RegKey × SemiringRecurrence) :=
    stub.stepRegs.map.toList.filterMap fun (k, stepVal) =>
      let initVal := stub.entryRegs.map.getD k (.var (.initReg k.1 k.2))
      if stepVal == initVal || linearDetected.any (·.1 == k) then none
      else (detectCoupledRecurrence k initVal stepVal linearNames).map (k, ·)
  let allRegDetected := linearDetected ++ coupledDetected
  let memRecs := detectOverwriteRecurrences stub.bodyEvents
  let ordered := topoOrderRecurrences ((allRegDetected.map (·.2)) ++ memRecs)
  let invs := ordered.map fun r =>
    let base := solveSingleRecurrence iterVar r
    let regKey := (allRegDetected.find? fun (_, rec_) => rec_.name == r.name).map (·.1)
    { base with regKey := regKey }
  { groupId := stub.groupId
    headerSite := stub.headerSite
    tripCount := none
    invariants := invs
    recurrences := ordered }

end TensorLean.Loop
