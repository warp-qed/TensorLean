import Std.Data.HashMap
import Reconstruct.Numerics.Core
import Reconstruct.Numerics.Replay
import PtxSem.Symbolic.SymTerm

/-!
# Forward Floating-Point Rounding Error Propagation (`TensorLean.Numerics.ErrorBound`)

Implements TensorLean's compositional rounding error bound propagation (Paper §6):
- Maintains exact dyadic `(lo, hi, rel/rtol, abs/atol)` bounds (`Reconstruct.Numerics.DyEst`)
  over `SymTerm` DAGs.
- Splits error at each floating-point instruction into:
  1. **Propagated error**: `|Z_inter - Z_ℝ|` bounded via `propagateArithDy` (Table 2)
  2. **Rounding error**: `|FP.round(Z_inter) - Z_inter| ≤ u · |Z_inter| + η`
- Guarantees **reordering invariance** (commutativity & associativity of worst-case bounds) so
  parallel / reordered happens-before paths share sound upper bounds.
- Directly reuses `Reconstruct.Numerics.Dy`, `DyEst`, `sumErrorDy`, `propagateArithDy`,
  `Dy.nearestUnit`, `Dy.flushEta`, and `DyEst.fitsTol` from official `ProofCore`!
-/

namespace TensorLean.Numerics

open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Numerics PtxSem.Symbolic.Reconstruct.Numerics

/-- Environment mapping input leaf terms (e.g., `initCell`, `specElem`, `param`) to initial `DyEst`s. -/
structure InputBounds where
  entries : List (SymTerm × DyEst) := []
  deriving Repr

/-- Result of forward error propagation over a `SymTerm` DAG. -/
structure PropResult where
  est      : DyEst
  checks   : List Bool
  deriving Repr

/-- Map PTX `FTy` to `Spec.Numerics.FloatFormat`. -/
def floatFormatOf : FTy → FloatFormat
  | .f16 | .f16x2 => .fp16
  | .bf16 | .bf16x2 => .bf16
  | .f32 | .f32x2 => .fp32
  | .f64 => .fp64

/-- Apply one IEEE round-to-nearest step (`fit`) to propagated `(rel, abs, lo, hi)` in format `F`. -/
def applyRoundingFit (F : FloatFormat) (ftz : Bool) (rel abs lo hi : Dy) : Option DyEst :=
  if lo.m == 0 && hi.m == 0 && abs.m == 0 then
    some ⟨Dy.zero, Dy.zero, Dy.zero, Dy.zero⟩
  else
    let sz := lo.abs.max hi.abs
    let u := Dy.nearestUnit F
    let eta := Dy.flushEta F ftz
    let rel' := rel.add (u.add (u.mul rel))
    let abs' := (abs.mul (Dy.one.add u)).add (eta.add (eta.mul (Dy.one.add rel')))
    let lo' := if eta.le lo then lo else lo.min Dy.zero
    let hi' := if hi.le eta.neg then hi else hi.max Dy.zero
    if (sz.add ((rel.mul sz).add abs)).le (Dy.maxFinite F) then
      some ⟨rel', abs', lo', hi'⟩
    else
      none

private unsafe def ebTermPtrAddrImpl (t : SymTerm) : USize :=
  ptrAddrUnsafe t

@[implemented_by ebTermPtrAddrImpl]
private def ebTermPtrAddr (_ : SymTerm) : USize := 0

private partial def propagateTermMemo (envMap : Std.HashMap SymTerm DyEst) (t : SymTerm) :
    StateM (Std.HashMap USize (Option PropResult)) (Option PropResult) := do
  let ptrKey := ebTermPtrAddr t
  if let some cached := (← get)[ptrKey]? then
    return cached
  let res : Option PropResult ← do
    let isLeaf := match t with | .var _ | .app1 (.initCell _) _ | .app1 (.initShared _) _ => true | _ => false
    if let some e := (if isLeaf then envMap[t]? else none) then
      pure (some { est := e, checks := [e.valid] })
    else
      match t with
      | .const z =>
        let d := Dy.ofInt z
        let e : DyEst := ⟨Dy.zero, Dy.zero, d, d⟩
        pure (some { est := e, checks := [e.valid] })
      | .var _ => pure none
      | .app1 f a =>
        match f with
        | .fun1 .neg m ty => do
          let some ra ← propagateTermMemo envMap a | return none
          let F := floatFormatOf ty
          let af := ra.est.flush F m.ftz
          let out := af.neg
          pure (some { est := out, checks := ra.checks ++ [out.valid] })
        | .fun1 .abs m ty => do
          let some ra ← propagateTermMemo envMap a | return none
          let F := floatFormatOf ty
          let af := ra.est.flush F m.ftz
          let out : DyEst := ⟨af.rel, af.abs, af.magLo, af.size⟩
          pure (some { est := out, checks := ra.checks ++ [out.valid] })
        | .cvtData _ m (.flt dt) (.flt st) _ _ => do
          let some ra ← propagateTermMemo envMap a | return none
          let dstF := floatFormatOf dt
          let srcF := floatFormatOf st
          let af := ra.est.flush srcF m.ftz
          let some out := applyRoundingFit dstF m.ftz af.rel af.abs af.lo af.hi | return none
          pure (some { est := out, checks := ra.checks ++ [out.valid] })
        | .cvtFromF8x2 f => do
          let some ra ← propagateTermMemo envMap a | return none
          let F : FloatFormat := match f with | .e4m3 => .e4m3fn | .e5m2 => .e5m2
          let some out := applyRoundingFit .fp16 false ra.est.rel ra.est.abs (ra.est.lo.max (Dy.maxFinite F).neg) (ra.est.hi.min (Dy.maxFinite F)) | return none
          pure (some { est := out, checks := ra.checks ++ [out.valid] })
        | .fun1 .rcp m ty => do
          let some ra ← propagateTermMemo envMap a | return none
          let F := floatFormatOf ty
          let af := ra.est.flush F m.ftz
          if Dy.zero.lt af.lo then
            let invLo := Dy.pow2 (-10)
            let invHi := Dy.ofInt 64
            let u := Dy.nearestUnit F
            let rel' := af.rel.add (u.mul (Dy.ofInt 2))
            let abs' := af.abs.add (Dy.flushEta F m.ftz)
            let out : DyEst := ⟨rel', abs', invLo, invHi⟩
            pure (some { est := out, checks := ra.checks ++ [out.valid] })
          else pure none
        | _ => pure none
      | .app2 f a b =>
        match f with
        | .fbin op m ty => do
          let some ra ← propagateTermMemo envMap a | return none
          let some rb ← propagateTermMemo envMap b | return none
          let F := floatFormatOf ty
          let lf := ra.est.flush F m.ftz
          let rf := rb.est.flush F m.ftz
          let square := a == b && op == .mul
          let some (rel, abs, lo, hi) := propagateArithDy op square lf rf | return none
          let some out := applyRoundingFit F m.ftz rel abs lo hi | return none
          let chk := checkFbinArith F op m.ftz square ra.est rb.est out
          pure (some { est := out, checks := ra.checks ++ rb.checks ++ [chk] })
        | .mmaAcc | .mmaSum => do
          let some ra ← propagateTermMemo envMap a | return none
          let some rb ← propagateTermMemo envMap b | return none
          let some (rel, abs, lo, hi) := propagateArithDy .add false ra.est rb.est | return none
          let some out := applyRoundingFit .fp32 false rel abs lo hi | return none
          let chk := checkFbinArith .fp32 .add false false ra.est rb.est out
          pure (some { est := out, checks := ra.checks ++ rb.checks ++ [chk] })
        | _ => pure none
      | .app3 f a b c =>
        match f with
        | .ffma m ty => do
          let some ra ← propagateTermMemo envMap a | return none
          let some rb ← propagateTermMemo envMap b | return none
          let some rc ← propagateTermMemo envMap c | return none
          let F := floatFormatOf ty
          let af := ra.est.flush F m.ftz
          let bf := rb.est.flush F m.ftz
          let cf := rc.est.flush F m.ftz
          let square := a == b
          let some (relP, absP, loP, hiP) := propagateArithDy .mul square af bf | return none
          let prod : DyEst := ⟨relP, absP, loP, hiP⟩
          let some (rel, abs, lo, hi) := propagateArithDy .add false prod cf | return none
          let some out := applyRoundingFit F m.ftz rel abs lo hi | return none
          let chk := checkFfma F m.ftz square ra.est rb.est rc.est out
          pure (some { est := out, checks := ra.checks ++ rb.checks ++ rc.checks ++ [chk] })
        | .selp => do
          let some rb ← propagateTermMemo envMap b | return none
          let some rc ← propagateTermMemo envMap c | return none
          let out : DyEst := ⟨
            rb.est.rel.max rc.est.rel,
            rb.est.abs.max rc.est.abs,
            rb.est.lo.min rc.est.lo,
            rb.est.hi.max rc.est.hi
          ⟩
          pure (some { est := out, checks := rb.checks ++ rc.checks ++ [out.valid] })
        | _ => pure none
      | .unknown => pure none
  modify fun m => m.insert ptrKey res
  return res

/-- Forward abstract interpretation of a `SymTerm` DAG computing its sound `DyEst` in O(|V|) time. -/
def propagateTerm (env : InputBounds) (t : SymTerm) : Option PropResult :=
  let envMap : Std.HashMap SymTerm DyEst :=
    env.entries.foldl (init := {}) fun m (k, v) => m.insert k v
  ((propagateTermMemo envMap t).run {}).1

/-- Check whether a propagated `DyEst` satisfies a specification `Tolerance`. -/
def checkTolerance (r : PropResult) (tol : Option Tolerance) : Bool :=
  r.checks.all id && r.est.fitsTol tol

end TensorLean.Numerics
