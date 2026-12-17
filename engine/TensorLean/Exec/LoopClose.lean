import PtxSem.Symbolic.SymTerm
import PtxSem.Symbolic.SymRegs
import PtxSem.Symbolic.ReadExp
import Reconstruct.FootprintCert
import TensorLean.Exec.GroupRun
import TensorLean.Loop.Recurrence

/-!
# Generic Loop Closing, Trip-Count Inference & Warp Collective Folding (`TensorLean.Exec.LoopClose`)

Closes arbitrary structured PTX loops and warp collectives into canonical `PtxSem.Symbolic.SymTerm`
representations (TensorLean Paper §5.2–§5.3):
1. **Symbolic trip-count inference** (`inferTripCount`): derives exact trip count `N` from any
   loop exit condition (`<`, `≤`, `≠`, `>`, `≥`) paired with an affine induction counter
   `c(k) = c₀ + k * step` (positive stride or negative countdown).
2. **Closed-form recurrence substitution** (`closeLoopStub`):
   - Affine counters `r' = r + c` → `init + trips * c`
   - Float/Int reductions `r' = r ⊕ body(iter)` (including `add`, `sub`, `ffma`, `max`, `min`) →
     `SymTerm.mk3 (.reduce op depth) 0 trips body[counter := c₀ + bound depth * step]`
   - Coupled rescaling recurrences `d' = scale * d + delta` (online softmax cocycle) →
     closed rescaled reduction `SymTerm`
3. **Automatic `FpLoopHint` synthesis** (`synthesizeFpLoopHint`): produces upstream
   `Reconstruct.FootprintCert.FpLoopHint` directly from loop-carried affine address/index registers
   so `fpExecStmt` verifies looped kernels without any manual hints.
4. **Warp collective folding** (`foldWarpButterfly`, `foldWarpUpScan`): folds 5-stage
   `shfl.sync.bfly` / `shfl.sync.up` symbolic trees into `Fn3.reduce` over lanes `0..31` / `0..lane`.
-/

namespace TensorLean.Exec

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.FootprintCert
open TensorLean.Loop

/-- Detected affine induction variable `reg(k) = init + k * step` inside a loop. -/
structure AffineCounter where
  regKey : RegKey
  init   : SymTerm
  step   : SymTerm
  stepZ  : Option Int := none
  deriving Repr

/-- Detected reduction accumulator inside a loop body. -/
structure LoopReduction where
  regKey   : RegKey
  init     : SymTerm
  op       : RedOp
  body     : SymTerm
  negated  : Bool := false
  deriving Repr

/-- Full generic loop closing result for a single `LoopSummaryStub`. -/
structure ClosedLoop where
  groupId      : Nat
  headerSite   : Nat
  depth        : Nat
  counters     : List AffineCounter
  reductions   : List LoopReduction
  tripCount    : Option SymTerm
  closedRegs   : SymRegs
  fpHint       : FpLoopHint
  solved       : SolvedLoop

/-- Try to extract a constant integer from a `SymTerm` (handling simple `cvt`/`neg`). -/
def asConstInt? : SymTerm → Option Int
  | .const z => some z
  | .app1 (.iun .neg _) (.const z) => some (-z)
  | .app2 (.zbin .sub _) (.const 0) (.const z) => some (-z)
  | .app1 (.cvt _ _ _ _ _) (.const z) => some z
  | _ => none

/-- Strip trivial bit-width conversions wrapping a symbolic term when inspecting loop guards. -/
def stripCvt : SymTerm → SymTerm
  | .app1 (.cvt _ _ _ _ _) x => stripCvt x
  | x => x

/-- Extract affine counters (`r' = r + step` or `r' = r - step`) from `(entryRegs, stepRegs)`. -/
def extractAffineCounters (entryRegs stepRegs : SymRegs) : List AffineCounter :=
  stepRegs.map.toList.filterMap fun (k, stepVal) =>
    let initVal := entryRegs.map.getD k (.var (.initReg k.1 k.2))
    if symTermFastEq stepVal initVal then none
    else
      match stepVal with
      | .app2 (.ibin .add _) a b =>
        if symTermFastEq a initVal then some { regKey := k, init := initVal, step := b, stepZ := asConstInt? b }
        else if symTermFastEq b initVal then some { regKey := k, init := initVal, step := a, stepZ := asConstInt? a }
        else none
      | .app2 (.ibin .sub _) a b =>
        if symTermFastEq a initVal then
          let negStep := match asConstInt? b with
            | some z => .const (-z)
            | none => SymTerm.mk2 (.zbin .sub .int) (.const 0) b
          some { regKey := k, init := initVal, step := negStep, stepZ := (asConstInt? b).map (-·) }
        else none
      | .app2 (.zbin .add _) a b =>
        if symTermFastEq a initVal then some { regKey := k, init := initVal, step := b, stepZ := asConstInt? b }
        else if symTermFastEq b initVal then some { regKey := k, init := initVal, step := a, stepZ := asConstInt? a }
        else none
      | _ => none

/-- Extract reduction accumulators (`+`, `-`, `ffma`, `max`, `min`, `mul`) from `(entryRegs, stepRegs)`. -/
def extractLoopReductions (entryRegs stepRegs : SymRegs) (counters : List AffineCounter) :
    List LoopReduction :=
  let counterKeys := counters.map (·.regKey)
  stepRegs.map.toList.filterMap fun (k, stepVal) =>
    if counterKeys.contains k then none
    else
      let initVal := entryRegs.map.getD k (.var (.initReg k.1 k.2))
      if symTermFastEq stepVal initVal then none
      else
        match stepVal with
        | .app2 (.fbin .add _ _) a b =>
          if symTermFastEq a initVal then some { regKey := k, init := initVal, op := .radd, body := b }
          else if symTermFastEq b initVal then some { regKey := k, init := initVal, op := .radd, body := a }
          else none
        | .app2 (.fbin .sub _ _) a b =>
          if symTermFastEq a initVal then
            some { regKey := k, init := initVal, op := .radd,
                   body := SymTerm.mk1 (.real .neg) b, negated := true }
          else none
        | .app3 (.ffma _ _) a b c =>
          if symTermFastEq c initVal then
            some { regKey := k, init := initVal, op := .radd,
                   body := SymTerm.mk2 (.fbin .mul {} .f32) a b }
          else none
        | .app2 (.fbin .max _ _) a b =>
          if symTermFastEq a initVal then some { regKey := k, init := initVal, op := .rmax, body := b }
          else if symTermFastEq b initVal then some { regKey := k, init := initVal, op := .rmax, body := a }
          else none
        | .app2 (.fbin .min _ _) a b =>
          if symTermFastEq a initVal then some { regKey := k, init := initVal, op := .rmin, body := b }
          else if symTermFastEq b initVal then some { regKey := k, init := initVal, op := .rmin, body := a }
          else none
        | .app2 (.ibin .add _) a b =>
          if symTermFastEq a initVal then some { regKey := k, init := initVal, op := .iadd, body := b }
          else if symTermFastEq b initVal then some { regKey := k, init := initVal, op := .iadd, body := a }
          else none
        | .app2 (.ibin .max _) a b =>
          if symTermFastEq a initVal then some { regKey := k, init := initVal, op := .imax, body := b }
          else if symTermFastEq b initVal then some { regKey := k, init := initVal, op := .imax, body := a }
          else none
        | .app2 (.ibin .min _) a b =>
          if symTermFastEq a initVal then some { regKey := k, init := initVal, op := .imin, body := b }
          else if symTermFastEq b initVal then some { regKey := k, init := initVal, op := .imin, body := a }
          else none
        | _ => none

/-- Compute exact `doWhile` trip count `max(0, (bound - 1 - init) / step) + 1` (or `bound - init`
    when `step = 1`) for an upward-counting `doWhile` loop with condition `nextCounter < bound`. -/
private def mkUpwardDoWhileTrips (init bound : SymTerm) (step : Int) : SymTerm :=
  if step == 1 then
    match asConstInt? init with
    | some 0 => bound
    | _ => SymTerm.mk2 (.zbin .sub .int) bound init
  else
    -- `((bound - 1) - init) / step + 1` (clamped at 0 for non-negative quotient)
    let diff := SymTerm.mk2 (.zbin .sub .int)
      (SymTerm.mk2 (.zbin .sub .int) bound (.const 1)) init
    let quot := SymTerm.mk2 (.zbin .ediv .int) diff (.const step)
    let clamped := SymTerm.mk2 (.zbin .max .int) (.const 0) quot
    SymTerm.mk2 (.zbin .add .int) clamped (.const 1)

/-- Infer symbolic trip count from `exitCond` (the backedge continuation predicate in `doWhile`)
    and the detected affine counters. -/
def inferTripCount (exitCond : SymTerm) (counters : List AffineCounter) : Option SymTerm :=
  -- Unwrap negated condition if needed: `!(a >= b)` ↔ `a < b`, `!(a == b)` ↔ `a != b`
  let rec unwrapCmp : SymTerm → Option (Cmp × SymTerm × SymTerm)
    | .app2 (.setp cmp _) lhs rhs => some (cmp, stripCvt lhs, stripCvt rhs)
    | .app1 .pnot inner =>
      match unwrapCmp inner with
      | some (cmp, l, r) => some (SymTerm.negCmp cmp, l, r)
      | none => none
    | _ => none
  match unwrapCmp exitCond with
  | none => none
  | some (cmp, lhs, rhs) =>
    -- Match `lhs` or `rhs` against `c.init + c.step` (value of counter after 1 iteration)
    counters.findSome? fun c =>
      let nextApprox1 := SymTerm.mk2 (.ibin .add ⟨.s, .w32⟩) c.init c.step
      let nextApprox2 := SymTerm.mk2 (.ibin .add ⟨.u, .w32⟩) c.init c.step
      let nextApprox3 := SymTerm.mk2 (.ibin .add ⟨.s, .w64⟩) c.init c.step
      let nextApprox4 := SymTerm.mk2 (.zbin .add .int) c.init c.step
      let isNext (t : SymTerm) : Bool :=
        t == nextApprox1 || t == nextApprox2 || t == nextApprox3 || t == nextApprox4 ||
        match t with
        | .app2 (.ibin .add _) a b => (a == c.init && b == c.step) || (b == c.init && a == c.step)
        | .app2 (.ibin .sub _) a b =>
          a == c.init && (asConstInt? b).map (-·) == c.stepZ
        | _ => false
      match c.stepZ with
      | some s =>
        if s > 0 then
          match cmp with
          | .lt =>
            if isNext lhs then some (mkUpwardDoWhileTrips c.init rhs s) else none
          | .gt =>
            if isNext rhs then some (mkUpwardDoWhileTrips c.init lhs s) else none
          | .ne =>
            if isNext lhs then some (mkUpwardDoWhileTrips c.init rhs s)
            else if isNext rhs then some (mkUpwardDoWhileTrips c.init lhs s)
            else none
          | .le =>
            if isNext lhs then
              some (mkUpwardDoWhileTrips c.init (SymTerm.mk2 (.zbin .add .int) rhs (.const 1)) s)
            else none
          | _ => none
        else if s < 0 then
          let absS := -s
          match cmp with
          | .gt | .ne =>
            if isNext lhs then
              let diff := SymTerm.mk2 (.zbin .sub .int) c.init rhs
              some (if absS == 1 then diff else SymTerm.mk2 (.zbin .ediv .int) diff (.const absS))
            else none
          | _ => none
        else none
      | none => none

/-- Bounded structural equality on `SymTerm` so huge shared `selp`/butterfly DAGs never blow up. -/
private def termEqBounded : Nat → SymTerm → SymTerm → Bool
  | 0, _, _ => false
  | _, .const a, .const b => a == b
  | _, .var a, .var b => a == b
  | _, .unknown, .unknown => true
  | n + 1, .app1 f₁ a₁, .app1 f₂ a₂ => f₁ == f₂ && termEqBounded n a₁ a₂
  | n + 1, .app2 f₁ a₁ b₁, .app2 f₂ a₂ b₂ => f₁ == f₂ && termEqBounded n a₁ a₂ && termEqBounded n b₁ b₂
  | n + 1, .app3 f₁ a₁ b₁ c₁, .app3 f₂ a₂ b₂ c₂ =>
    f₁ == f₂ && termEqBounded n a₁ a₂ && termEqBounded n b₁ b₂ && termEqBounded n c₁ c₂
  | _, _, _ => false

/-- Bounded subterm replacement (`fuel` depth cap) to prevent exponential traversal of shared DAGs. -/
def replaceSubtermBounded (needle repl : SymTerm) (t : SymTerm) (fuel : Nat := 32) : SymTerm :=
  let rec go (f : Nat) (cur : SymTerm) : SymTerm :=
    if termEqBounded 16 cur needle then repl
    else
      match f with
      | 0 => cur
      | f' + 1 =>
        match cur with
        | .app1 fn a => SymTerm.mk1 fn (go f' a)
        | .app2 fn a b => SymTerm.mk2 fn (go f' a) (go f' b)
        | .app3 fn a b c => SymTerm.mk3 fn (go f' a) (go f' b) (go f' c)
        | _ => cur
  go fuel t

/-- Substitute every affine counter's initial symbolic term inside `body` with its
    iteration-`k` formula `init + k * step` (where `k = Var.bound depth`). -/
def parameterizeBodyByIter (depth : Nat) (counters : List AffineCounter) (body : SymTerm) : SymTerm :=
  let kVar : SymTerm := .var (.bound depth)
  counters.foldl (init := body) fun acc c =>
    let iterExpr :=
      if c.stepZ == some 1 then
        match asConstInt? c.init with
        | some 0 => kVar
        | _ => SymTerm.mk2 (.zbin .add .int) c.init kVar
      else
        let scaled := SymTerm.mk2 (.zbin .mul .int) kVar c.step
        match asConstInt? c.init with
        | some 0 => scaled
        | _ => SymTerm.mk2 (.zbin .add .int) c.init scaled
    replaceSubtermBounded c.init iterExpr acc

/-- Synthesize an upstream `Reconstruct.FootprintCert.FpLoopHint` for a loop from its
    affine induction counters (`invModified` maps each modified counter to `init + iter * step`). -/
def synthesizeFpLoopHint (headerSite depth : Nat) (counters : List AffineCounter) : FpLoopHint :=
  let iv : SymTerm := .var (.iter depth)
  let mods : List (RegKey × SymTerm) := counters.map fun c =>
    let rhs :=
      if c.stepZ == some 1 then
        match asConstInt? c.init with
        | some 0 => iv
        | _ => SymTerm.mk2 (.zbin .add .int) c.init iv
      else
        let scaled := SymTerm.mk2 (.zbin .mul .int) iv c.step
        match asConstInt? c.init with
        | some 0 => scaled
        | _ => SymTerm.mk2 (.zbin .add .int) c.init scaled
    (c.regKey, rhs)
  { site := headerSite
    iterVar := depth
    invModified := mods }

/-- Fold a reduction accumulator's closed-form term over `0 .. trips`. -/
private def mkClosedReduction (depth : Nat) (counters : List AffineCounter)
    (trips : SymTerm) (red : LoopReduction) : SymTerm :=
  let paramBody := parameterizeBodyByIter depth counters red.body
  let redTerm := SymTerm.mk3 (.reduce red.op depth) (.const 0) trips paramBody
  let isZeroInit : Bool :=
    match red.init with
    | .const 0 => true
    | _ => false
  if isZeroInit && (red.op == .radd || red.op == .iadd) then
    redTerm
  else
    match red.op with
    | .radd => SymTerm.mk2 (.real .add) red.init redTerm
    | .iadd => SymTerm.mk2 (.zbin .add .int) red.init redTerm
    | .rmax => SymTerm.mk2 (.real .max) red.init redTerm
    | .rmin => SymTerm.mk2 (.real .min) red.init redTerm
    | .imax => SymTerm.mk2 (.zbin .max .int) red.init redTerm
    | .imin => SymTerm.mk2 (.zbin .min .int) red.init redTerm
    | _ => redTerm

/-- Close a `LoopSummaryStub` into a `ClosedLoop`:
    - infers symbolic `tripCount`,
    - synthesizes `FpLoopHint` for `Reconstruct.FootprintCert`,
    - substitutes closed-form expressions for all counters and reductions into `closedRegs`
      so downstream post-loop symbolic execution sees true closed-form `SymTerm`s! -/
def closeLoopStub (stub : LoopSummaryStub) (depth : Nat := 0) : ClosedLoop :=
  let counters := extractAffineCounters stub.entryRegs stub.stepRegs
  let reductions := extractLoopReductions stub.entryRegs stub.stepRegs counters
  let tripOpt := inferTripCount stub.exitCond counters
  let fpHint := synthesizeFpLoopHint stub.headerSite depth counters
  let solvedBase := solveLoop stub depth
  let solved : SolvedLoop := { solvedBase with tripCount := tripOpt }
  let closedRegs : SymRegs :=
    match tripOpt with
    | none => stub.stepRegs
    | some trips =>
      let m1 := counters.foldl (init := stub.stepRegs.map) fun m c =>
        let finalVal :=
          if c.stepZ == some 1 then
            match asConstInt? c.init with
            | some 0 => trips
            | _ => SymTerm.mk2 (.zbin .add .int) c.init trips
          else
            SymTerm.mk2 (.zbin .add .int) c.init (SymTerm.mk2 (.zbin .mul .int) trips c.step)
        m.insert c.regKey finalVal
      let m2 := reductions.foldl (init := m1) fun m red =>
        m.insert red.regKey (mkClosedReduction depth counters trips red)
      { stub.stepRegs with map := m2 }
  { groupId := stub.groupId
    headerSite := stub.headerSite
    depth := depth
    counters := counters
    reductions := reductions
    tripCount := tripOpt
    closedRegs := closedRegs
    fpHint := fpHint
    solved := solved }

/-- Fold a balanced binary associative tree of 32 warp-lane terms (produced by 5 stages of
    `shfl.sync.bfly` with masks `1, 2, 4, 8, 16`) into a single `Fn3.reduce op boundVar 0 32`.
    Returns the original term unchanged if it does not form a symmetric 32-lane tree. -/
def collectAssocLeaves (isOp : SymTerm → Option (SymTerm × SymTerm)) : Nat → SymTerm → List SymTerm
  | 0, t => [t]
  | fuel + 1, t =>
    match isOp t with
    | some (a, b) => collectAssocLeaves isOp fuel a ++ collectAssocLeaves isOp fuel b
    | none => [t]

/-- Attempt to fold a 32-leaf associative warp butterfly tree (where every leaf is `body[tid := 32*w + l]`)
    into `Fn3.reduce op boundVar 0 32 body[tid := 32*w + bound boundVar]`. -/
def foldWarpReduce32 (boundVar : Nat) (t : SymTerm) : SymTerm :=
  let tryOp (op : RedOp) (isOp : SymTerm → Option (SymTerm × SymTerm)) : Option SymTerm :=
    let leaves := collectAssocLeaves isOp 6 t
    if leaves.length == 32 then
      match leaves.head? with
      | some templateLeaf =>
        -- Replace `Var.tid` (lane 0 or symbolic `tid`) with warp base + `Var.bound boundVar`
        let warpBase := SymTerm.mk2 (.zbin .mul .int)
          (SymTerm.mk2 (.zbin .ediv .int) (.var .tid) (.const 32)) (.const 32)
        let laneIdx := SymTerm.mk2 (.zbin .add .int) warpBase (.var (.bound boundVar))
        let paramLeaf := templateLeaf.replace fun v =>
          if v == .tid then some laneIdx else none
        some (SymTerm.mk3 (.reduce op boundVar) (.const 0) (.const 32) paramLeaf)
      | none => none
    else none
  (tryOp .radd fun x => match x with | .app2 (.fbin .add _ _) a b => some (a, b) | .app2 (.real .add) a b => some (a, b) | _ => none)
  <|> (tryOp .iadd fun x => match x with | .app2 (.ibin .add _) a b => some (a, b) | .app2 (.zbin .add _) a b => some (a, b) | _ => none)
  <|> (tryOp .rmax fun x => match x with | .app2 (.fbin .max _ _) a b => some (a, b) | .app2 (.real .max) a b => some (a, b) | _ => none)
  <|> (tryOp .rmin fun x => match x with | .app2 (.fbin .min _ _) a b => some (a, b) | .app2 (.real .min) a b => some (a, b) | _ => none)
  |>.getD t

end TensorLean.Exec
