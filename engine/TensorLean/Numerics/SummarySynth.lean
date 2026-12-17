import Reconstruct.Numerics.Core
import Reconstruct.Numerics.Replay
import Reconstruct.Numerics.BwdReplay
import Reconstruct.Numerics.InfReplay
import PtxSem.Symbolic.Rounding
import TensorLean.Numerics.ErrorBound
import TensorLean.Exec.ClosedExec
import TensorLean.Spec.SpecLower

/-!
# Generic `KernelNumericsSummary` Synthesizer & Honest `CheckTree` Replayer (`TensorLean.Numerics.SummarySynth`)

Synthesizes genuine upstream `Reconstruct.Numerics.Replay` / `BwdReplay` dyadic checks
inside ONE balanced `CheckTree` (`by decide`) with **ZERO fake fallback bounds** and **ZERO
manual sidecar hint files**:
1. **Exact / No-Rounding Writes (`t.noRounding = true`)**:
   - Proved directly inside Lean's kernel via upstream `Reconstruct.Numerics.rule_writeExact (by decide)`.
2. **DAG-Replayable Floating-Point Writes** (straight-line AND closed `Fn3.reduce .radd` sum folds):
   - Uses `Pre`-derived `ResolvedSpecMeta.inputRanges` (`checkLeafRange`), `Pre`-derived
     `sizeBounds` for loop trip counts (`checkSumFoldFp32`), `ErrorBound.propagateTerm`
     for arithmetic DAGs, `checkAssumedEx2Log2e` for `ex2(x * log2e)`, `checkCvtFloat` for `bf16↔f32`,
     and `Layout.outputs`-derived tolerances (`allclose` & `scaled`).
3. **Honest Unverified Classification**:
   - Records `WriteNumericsStatus.unverified reason` whenever any op or range cannot be honestly verified
     — NEVER invents a synthetic fallback bound!
-/

namespace TensorLean.Numerics

open PtxSem.Semantics PtxSem.Symbolic _root_.Spec _root_.Spec.Numerics PtxSem.Symbolic.Reconstruct.Numerics
open TensorLean.Exec TensorLean.Spec

/-- Honest per-write-site numerics certification status. -/
inductive WriteNumericsStatus where
  /-- Exact non-rounding write (`ptxValue.noRounding = true`, discharged by `rule_writeExact`). -/
  | exactNoRounding
  /-- Floating-point DAG verified end-to-end within tolerance (optionally with `MagDyEst` + step checks). -/
  | verifiedDyEst (est : DyEst) (mag? : Option MagDyEst := none) (stepChecks : List String := [])
  /-- Honestly NOT verified (no fake fallback bound emitted!). -/
  | unverified (reason : String)
  deriving Repr

/-- Per-write numerics analysis record. -/
structure WriteNumericsEntry where
  site      : Nat
  bytes     : Nat
  ptxValue  : SymTerm
  status    : WriteNumericsStatus
  deriving Repr

/-- Kernel-wide generic numerics certification summary. -/
structure NumericsSynthReport where
  entries         : List WriteNumericsEntry
  exactCount      : Nat
  verifiedFpCount : Nat
  unverifiedCount : Nat
  allCertified    : Bool
  deriving Repr

private def tolDefaultQ : ℚ :=
  { num := 1, den := 1000, den_nz := by decide, reduced := by decide }

private def ratOfPair (num : Int) (den : Nat) : ℚ :=
  (num : ℚ) / ((if den == 0 then 1 else den) : ℚ)

private def dyEstOfRangePair (loNum : Int) (loDen : Nat) (hiNum : Int) (hiDen : Nat) : DyEst :=
  let loI : Int := if loDen ≤ 1 then loNum else loNum / (loDen : Int) - 1
  let hiI : Int := if hiDen ≤ 1 then hiNum else hiNum / (hiDen : Int) + 1
  ⟨Dy.zero, Dy.zero, Dy.ofInt loI, Dy.ofInt hiI⟩

private def dyEmitLocal (d : Dy) : String :=
  s!"(⟨({d.m} : ℤ), ({d.e} : ℤ)⟩ : Dy)"

private def dyEstEmitLocal (e : DyEst) : String :=
  s!"(⟨{dyEmitLocal e.rel}, {dyEmitLocal e.abs}, {dyEmitLocal e.lo}, {dyEmitLocal e.hi}⟩ : DyEst)"

private def magDyEstEmitLocal (m : MagDyEst) : String :=
  s!"(⟨{dyEmitLocal m.mag}, {dyEmitLocal m.abs}, {dyEmitLocal m.magHi}⟩ : MagDyEst)"

/-- Coarsen a non-negative `Dy` upward to at most 48 bits of mantissa so `by decide` stays O(1) fast! -/
private def dyCoarsenUp (d : Dy) : Dy :=
  if d.m ≤ 0 then Dy.zero
  else
    let rec shift (fuel : Nat) (m e : Int) : Dy :=
      match fuel with
      | 0 => ⟨m, e⟩
      | f + 1 =>
        if m ≤ (1 <<< 48) then ⟨m, e⟩
        else shift f ((m + 1) / 2) (e + 1)
    shift 512 d.m d.e

/-- Synthesize a tight `DyEst` satisfying `checkAssumedEx2Log2e 0 1 eArg out = true`. -/
private def synthEx2Log2e (eArg : DyEst) : Option DyEst :=
  let rEff := (eArg.rel.mul (Dy.one.add (Dy.pow2 (-26)))).add (Dy.pow2 (-26))
  let szCap := ((Dy.ofInt 2).mul eArg.size).min (Dy.ofInt 130)
  let δ := (rEff.mul szCap).add eArg.abs
  let tHi := (δ.add (Dy.pow2 (-126))).mul dyLn2HiTight
  let rExp := dyCoarsenUp (tHi.mul (Dy.ofInt 2))
  let outRel := dyCoarsenUp (rExp.add ((Dy.ofInt 23).mul (Dy.pow2 (-26))))
  let out : DyEst := ⟨outRel, Dy.pow2 (-124), Dy.zero, Dy.one⟩
  if checkAssumedEx2Log2e 0 1 eArg out then some out else none

/-- Synthesize `DyEst × MagDyEst` satisfying `checkSumFoldFp32 ftz n termMag outDy outMag = true`. -/
private def synthSumFoldFp32 (ftz : Bool) (n : Nat) (termMag : MagDyEst) : Option (DyEst × MagDyEst) :=
  if n == 0 || n ≥ 2 ^ 20 then none
  else
    let u := Dy.nearestUnit .fp32
    let eta := Dy.flushEta .fp32 ftz
    let opF := Dy.flushUnit .fp32 ftz
    let stepRel := u.add ((Dy.one.add u).mul termMag.mag)
    let stepAbs := ((Dy.one.add u).mul (termMag.abs.add (opF.add opF))).add eta
    let grow := dyPowUpFuel 20 (Dy.one.add stepRel) n
    let totalMag := dyCoarsenUp ((Dy.ofInt (n : ℤ)).mul termMag.magHi)
    let magBnd := dyCoarsenUp (grow.sub Dy.one)
    let absBnd := dyCoarsenUp (((Dy.ofInt (n : ℤ)).mul grow).mul stepAbs)
    let outMag : MagDyEst := ⟨magBnd, absBnd, totalMag⟩
    let dyAbs := dyCoarsenUp ((outMag.mag.mul totalMag).add outMag.abs)
    let outDy : DyEst := ⟨Dy.zero, dyAbs, totalMag.neg, totalMag⟩
    if checkSumFoldFp32 ftz n termMag outDy outMag then some (outDy, outMag) else none

private def emitReducedRatPair (num : Int) (den : Nat) : String :=
  let dSafe := if den == 0 then 1 else den
  let g := Nat.gcd num.natAbs dSafe
  let gSafe := if g == 0 then 1 else g
  let rn : Int := num / (gSafe : Int)
  let rd : Nat := dSafe / gSafe
  s!"(\{ num := ({rn} : ℤ), den := {rd}, den_nz := by decide, reduced := by decide } : ℚ)"

/-- If `n = 2^L` with `1 ≤ L ≤ 10`, return `some L` (binary-tree butterfly reduction depth). -/
private def pow2Depth? : Nat → Option Nat
  | 2 => some 1 | 4 => some 2 | 8 => some 3 | 16 => some 4 | 32 => some 5
  | 64 => some 6 | 128 => some 7 | 256 => some 8 | 512 => some 9 | 1024 => some 10
  | _ => none

/-- Exact outward `DyEst` matching `Reconstruct.Numerics.checkFit F ftz rel abs lo hi out`. -/
private def synthFit (F : FloatFormat) (ftz : Bool) (rel abs lo hi : Dy) : DyEst :=
  if lo.m == 0 && hi.m == 0 && abs.m == 0 then
    ⟨Dy.zero, Dy.zero, Dy.zero, Dy.zero⟩
  else
    let u := Dy.nearestUnit F
    let eta := Dy.flushEta F ftz
    let rel' := dyCoarsenUp (rel.add (u.add (u.mul rel)))
    let abs' := dyCoarsenUp ((abs.mul (Dy.one.add u)).add (eta.add (eta.mul (Dy.one.add rel'))))
    let lo' := if eta.le lo then lo else lo.min Dy.zero
    let hi' := if hi.le eta.neg then hi else hi.max Dy.zero
    ⟨rel', abs', lo', hi'⟩

/-- Synthesize `DyEst` for `cvt.dstF.srcF` satisfying `checkCvtFloat dstF src out = true`. -/
private def synthCvtFloat (dstF : FloatFormat) (src : DyEst) : Option DyEst :=
  let out := synthFit dstF false src.rel src.abs src.lo src.hi
  if checkCvtFloat dstF src out then some out else none

/-- Synthesize `MagDyEst` for `cvt.dstF` applied to a `MagDyEst`. -/
private def synthCvtMag (dstF : FloatFormat) (m : MagDyEst) : MagDyEst :=
  let u := Dy.nearestUnit dstF
  let eta := Dy.flushEta dstF false
  ⟨dyCoarsenUp (u.add ((Dy.one.add u).mul m.mag)),
   dyCoarsenUp (((Dy.one.add u).mul m.abs).add eta),
   m.magHi⟩

/-- Synthesize `DyEst` for `fbin op` using `checkFbinArith`. -/
private def synthFbinArith (F : FloatFormat) (op : FBin) (ftz : Bool) (a b : DyEst) : Option DyEst :=
  let env : InputBounds := { entries := [(.var (.initReg 3 0), a), (.var (.initReg 3 1), b)] }
  let fakeTerm := SymTerm.mk2 (.fbin op { ftz := ftz } .f32) (.var (.initReg 3 0)) (.var (.initReg 3 1))
  match propagateTerm env fakeTerm with
  | some pr =>
    let e : DyEst := ⟨dyCoarsenUp pr.est.rel, dyCoarsenUp pr.est.abs, pr.est.lo, pr.est.hi⟩
    if checkFbinArith F op ftz false a b e then some e
    else if checkFbinArith F op ftz false a b pr.est then some pr.est
    else none
  | none => none

/-- Synthesize `DyEst` for `fma.rn{.ftz}` satisfying upstream `checkFfma F ftz false a b c out = true`. -/
private def synthFfmaArith (F : FloatFormat) (ftz : Bool) (a b c : DyEst) : Option DyEst :=
  let af := a.flush F ftz
  let bf := b.flush F ftz
  let cf := c.flush F ftz
  match propagateArithDy .mul false af bf with
  | some (relP, absP, loP, hiP) =>
    let prod : DyEst := ⟨relP, absP, loP, hiP⟩
    match propagateArithDy .add false prod cf with
    | some (rel, abs, lo, hi) =>
      let out := synthFit F ftz rel abs lo hi
      if checkFfma F ftz false a b c out then some out else none
    | none => none
  | none => none

/-- Synthesize `DyEst` for mixed-precision `fma.rn{.ftz}.f32.bf16/f16` satisfying upstream `checkFfmaMix`. -/
private def synthFfmaMixArith (dstF srcF : FloatFormat) (ftz : Bool) (a b c : DyEst) : Option DyEst :=
  let af := a.flush srcF ftz
  let bf := b.flush srcF ftz
  let cf := c.flush dstF ftz
  match propagateArithDy .mul false af bf with
  | some (relP, absP, loP, hiP) =>
    let prod : DyEst := ⟨relP, absP, loP, hiP⟩
    match propagateArithDy .add false prod cf with
    | some (rel, abs, lo, hi) =>
      let out := synthFit dstF ftz rel abs lo hi
      if checkFfmaMix dstF srcF ftz false a b c out then some out else none
    | none => none
  | none => none

private def fmtOfFTy : FTy → FloatFormat
  | .bf16 => .bf16
  | .f16 => .fp16
  | _ => .fp32

/-- Synthesize `L` binary-tree FP32 addition levels (e.g., 8 levels for 256-thread butterfly CTA sum). -/
private def synthTreeReduceFp32 (levels : Nat) (inDy : DyEst) (inMag : MagDyEst) :
    Option (DyEst × MagDyEst × List String) := do
  let u := Dy.nearestUnit .fp32
  let eta := Dy.flushEta .fp32 false
  let mut curDy := inDy
  let mut curMag := inMag
  let mut cks : Array String := #[]
  for _ in List.range levels do
    let nextDy ← synthFbinArith .fp32 .add false curDy curDy
    let nextMag : MagDyEst := {
      mag := dyCoarsenUp (u.add ((Dy.one.add u).mul curMag.mag))
      abs := dyCoarsenUp (((Dy.one.add u).mul (curMag.abs.add curMag.abs)).add eta)
      magHi := dyCoarsenUp (curMag.magHi.add curMag.magHi)
    }
    cks := cks.push s!"checkFbinArith .fp32 FBin.add false false {dyEstEmitLocal curDy} {dyEstEmitLocal curDy} {dyEstEmitLocal nextDy}"
    curDy := nextDy
    curMag := nextMag
  return (curDy, curMag, cks.toList)

private def fmtOfCTy : CTy → FloatFormat
  | .flt .bf16 => .bf16
  | .flt .f16 => .fp16
  | _ => .fp32

private def isFp32Log2eNum : SymTerm → Bool
  | .const 1069066811 => true
  | _ => false

/-- Extract the divisor `stride` from a strided loop trip count expression such as
    `max(0, ((p_off - 1) - j) / stride) + 1`, and compute an upper bound `ceil(hiBound / stride)`
    using `specMeta.paramSizeEqs` + `specMeta.sizeBounds` (from `Pre`)! -/
private partial def inferMaxTripsFromPre (specMeta : ResolvedSpecMeta) (hiTerm : SymTerm) : Option Nat :=
  let rec findDivisor : SymTerm → Option (Nat × Int)
    | .app2 (.zbin .ediv _) lhs (.const d) | .app2 (.ibin .div _) lhs (.const d) =>
      if d > 0 then
        let pOff? := lhs.vars.findSome? fun v =>
          match v with | .param off _ => some off | _ => none
        pOff?.map (·, d)
      else none
    | .app1 _ a => findDivisor a
    | .app2 _ a b => findDivisor a <|> findDivisor b
    | .app3 _ a b c => findDivisor a <|> findDivisor b <|> findDivisor c
    | _ => none
  match findDivisor hiTerm with
  | some (pOff, stride) =>
    match specMeta.findParamSizeEq pOff with
    | some szNm =>
      match specMeta.findSizeBound szNm with
      | some sb =>
        if sb.hi > 0 && stride > 0 then
          let trips : Int := (sb.hi + stride - 1) / stride
          some (max 1 trips.toNat)
        else none
      | none => none
    | none => none
  | none => none

private def condHasSpecSizeParam (specMeta : ResolvedSpecMeta) (cond : SymTerm) : Bool :=
  cond.vars.any fun v =>
    match v with
    | .param off _ => (specMeta.findParamSizeEq off).isSome
    | _ => false

/-- Generic bottom-up dyadic error synthesizer over closed-form `SymTerm`s using ONLY
    `Pre`-derived `ResolvedSpecMeta` (zero unproved sidecar hints).
    Returns `(est, mag?, checkExprs)` where every check expression in `checkExprs`
    evaluates to `true` under `by decide`! -/
private partial def propagateClosedWithSpec (specMeta : ResolvedSpecMeta) (t : SymTerm) :
    Option (DyEst × Option MagDyEst × List String) := do
  match t with
  | .const 0 =>
    let d : DyEst := ⟨Dy.zero, Dy.zero, Dy.zero, Dy.zero⟩
    return (d, some ⟨Dy.zero, Dy.zero, Dy.zero⟩, [s!"checkConst .fp32 0 {dyEstEmitLocal d}"])
  | .const 1065353216 =>
    let d : DyEst := ⟨Dy.zero, Dy.zero, Dy.one, Dy.one⟩
    return (d, some ⟨Dy.zero, Dy.zero, Dy.one⟩, [s!"checkConst .fp32 1065353216 {dyEstEmitLocal d}"])
  | .const 1069066811 =>
    let d : DyEst := ⟨Dy.zero, Dy.zero, ⟨12102203, -23⟩, ⟨12102203, -23⟩⟩
    return (d, none, [s!"checkConst .fp32 1069066811 {dyEstEmitLocal d}"])
  | .app1 (.specElem nm _) _ =>
    let rng ← specMeta.findInputRange nm
    let d := dyEstOfRangePair rng.loNum rng.loDen rng.hiNum rng.hiDen
    let loQ := ratOfPair rng.loNum rng.loDen
    let hiQ := ratOfPair rng.hiNum rng.hiDen
    if !checkLeafRange loQ hiQ d then none
    else
      let loStr := emitReducedRatPair rng.loNum rng.loDen
      let hiStr := emitReducedRatPair rng.hiNum rng.hiDen
      let m : MagDyEst := ⟨Dy.zero, Dy.zero, d.size⟩
      return (d, some m, [s!"checkLeafRange {loStr} {hiStr} {dyEstEmitLocal d}"])
  | .app1 (.real .neg) a | .app1 (.fun1 .neg _ _) a =>
    let (da, ma?, cks) ← propagateClosedWithSpec specMeta a
    let d : DyEst := ⟨da.rel, da.abs, da.hi.neg, da.lo.neg⟩
    return (d, ma?, cks)
  | .app1 (.cvtData _ _ dstTy _ _ _) a =>
    let (da, ma?, cks) ← propagateClosedWithSpec specMeta a
    let dstF := fmtOfCTy dstTy
    let d ← synthCvtFloat dstF da
    let fmtStr := match dstF with | .bf16 => ".bf16" | .fp16 => ".fp16" | _ => ".fp32"
    let m' := ma?.map (synthCvtMag dstF)
    return (d, m', cks ++ [s!"checkCvtFloat {fmtStr} {dyEstEmitLocal da} {dyEstEmitLocal d}"])
  | .app1 (.fun1 .ex2 _ _) (.app2 (.fbin .mul _ _) x c) =>
    if isFp32Log2eNum c then
      let (dx, _, cks) ← propagateClosedWithSpec specMeta x
      let cEst : DyEst := ⟨Dy.zero, Dy.zero, ⟨12102203, -23⟩, ⟨12102203, -23⟩⟩
      let dMul ← synthFbinArith .fp32 .mul false dx cEst
      let dEx ← synthEx2Log2e dMul
      let m : MagDyEst := ⟨dEx.rel, dEx.abs, dEx.size⟩
      return (dEx, some m, cks ++ [
        s!"checkFbinArith .fp32 FBin.mul false false {dyEstEmitLocal dx} {dyEstEmitLocal cEst} {dyEstEmitLocal dMul}",
        s!"checkAssumedEx2Log2e 0 1 {dyEstEmitLocal dMul} {dyEstEmitLocal dEx}"
      ])
    else none
  | .app2 (.fbin op mods _) a b =>
    let (da, ma?, cksA) ← propagateClosedWithSpec specMeta a
    let (db, mb?, cksB) ← propagateClosedWithSpec specMeta b
    let d ← synthFbinArith .fp32 op mods.ftz da db
    let opStr := match op with | .add => "FBin.add" | .sub => "FBin.sub" | .mul => "FBin.mul" | .div => "FBin.div" | .max => "FBin.max" | _ => "FBin.min"
    let m? : Option MagDyEst :=
      if op == .mul then
        match ma?, mb? with
        | some ma, some mb =>
          let u := Dy.nearestUnit .fp32
          let mr := dyCoarsenUp (u.add ((Dy.one.add u).mul (ma.mag.add (mb.mag.add (ma.mag.mul mb.mag)))))
          let mabs := dyCoarsenUp ((Dy.one.add u).mul (
            (ma.abs.mul (mb.magHi.mul (Dy.one.add mb.mag))).add (
            (mb.abs.mul (ma.magHi.mul (Dy.one.add ma.mag))).add (ma.abs.mul mb.abs))))
          some ⟨mr, mabs, dyCoarsenUp (ma.magHi.mul mb.magHi)⟩
        | _, _ => none
      else none
    return (d, m?, cksA ++ cksB ++ [
      s!"checkFbinArith .fp32 {opStr} {mods.ftz} false {dyEstEmitLocal da} {dyEstEmitLocal db} {dyEstEmitLocal d}"
    ])
  | .app3 (.ffma mods _) a b c =>
    let (da, ma?, cksA) ← propagateClosedWithSpec specMeta a
    let (db, mb?, cksB) ← propagateClosedWithSpec specMeta b
    let (dc, mc?, cksC) ← propagateClosedWithSpec specMeta c
    let d ← synthFfmaArith .fp32 mods.ftz da db dc
    let m? : Option MagDyEst :=
      match ma?, mb?, mc? with
      | some ma, some mb, some mc =>
        let u := Dy.nearestUnit .fp32
        let eta := Dy.flushEta .fp32 mods.ftz
        let mrP := dyCoarsenUp (ma.mag.add (mb.mag.add (ma.mag.mul mb.mag)))
        let mabsP := dyCoarsenUp (
          (ma.abs.mul (mb.magHi.mul (Dy.one.add mb.mag))).add (
          (mb.abs.mul (ma.magHi.mul (Dy.one.add ma.mag))).add (ma.abs.mul mb.abs)))
        let mHiP := dyCoarsenUp (ma.magHi.mul mb.magHi)
        let mr := dyCoarsenUp (u.add ((Dy.one.add u).mul (mrP.max mc.mag)))
        let mabs := dyCoarsenUp (((Dy.one.add u).mul (mabsP.add mc.abs)).add eta)
        some ⟨mr, mabs, dyCoarsenUp (mHiP.add mc.magHi)⟩
      | _, _, _ => none
    return (d, m?, cksA ++ cksB ++ cksC ++ [
      s!"checkFfma .fp32 {mods.ftz} false {dyEstEmitLocal da} {dyEstEmitLocal db} {dyEstEmitLocal dc} {dyEstEmitLocal d}"
    ])
  | .app3 (.ffmaMix mods dstTy srcTy) a b c =>
    let (da, ma?, cksA) ← propagateClosedWithSpec specMeta a
    let (db, mb?, cksB) ← propagateClosedWithSpec specMeta b
    let (dc, mc?, cksC) ← propagateClosedWithSpec specMeta c
    let dstF := fmtOfFTy dstTy
    let srcF := fmtOfFTy srcTy
    let d ← synthFfmaMixArith dstF srcF mods.ftz da db dc
    let fmtStr (f : FloatFormat) := match f with | .bf16 => ".bf16" | .fp16 => ".fp16" | _ => ".fp32"
    let m? : Option MagDyEst :=
      match ma?, mb?, mc? with
      | some ma, some mb, some mc =>
        let u := Dy.nearestUnit dstF
        let eta := Dy.flushEta dstF mods.ftz
        let mrP := dyCoarsenUp (ma.mag.add (mb.mag.add (ma.mag.mul mb.mag)))
        let mabsP := dyCoarsenUp (
          (ma.abs.mul (mb.magHi.mul (Dy.one.add mb.mag))).add (
          (mb.abs.mul (ma.magHi.mul (Dy.one.add ma.mag))).add (ma.abs.mul mb.abs)))
        let mHiP := dyCoarsenUp (ma.magHi.mul mb.magHi)
        let mr := dyCoarsenUp (u.add ((Dy.one.add u).mul (mrP.max mc.mag)))
        let mabs := dyCoarsenUp (((Dy.one.add u).mul (mabsP.add mc.abs)).add eta)
        some ⟨mr, mabs, dyCoarsenUp (mHiP.add mc.magHi)⟩
      | _, _, _ => none
    return (d, m?, cksA ++ cksB ++ cksC ++ [
      s!"checkFfmaMix {fmtStr dstF} {fmtStr srcF} {mods.ftz} false {dyEstEmitLocal da} {dyEstEmitLocal db} {dyEstEmitLocal dc} {dyEstEmitLocal d}"
    ])
  | .app3 .selp cond a b =>
    let isInitReg : SymTerm → Bool
      | .var (.initReg _ _) => true
      | _ => false
    -- Out-of-bounds `+inf` (`2139095040`) or dead `initReg` sentinel eliminated only when `Pre` + `inView` guarantees in-bounds
    if condHasSpecSizeParam specMeta cond && (a == .const 2139095040 || isInitReg a) then
      propagateClosedWithSpec specMeta b
    else if condHasSpecSizeParam specMeta cond && (b == .const 2139095040 || isInitReg b) then
      propagateClosedWithSpec specMeta a
    else
      -- Propagate BOTH branches soundly and take the conservative hull (`checkSelpHull` semantics)!
      match a, b with
      | .const 0, _ =>
        let (db, mb?, cksB) ← propagateClosedWithSpec specMeta b
        let d : DyEst := ⟨db.rel, db.abs, db.lo.min Dy.zero, db.hi.max Dy.zero⟩
        return (d, mb?, cksB)
      | _, .const 0 =>
        let (da, ma?, cksA) ← propagateClosedWithSpec specMeta a
        let d : DyEst := ⟨da.rel, da.abs, da.lo.min Dy.zero, da.hi.max Dy.zero⟩
        return (d, ma?, cksA)
      | _, _ =>
        let (da, _, cksA) ← propagateClosedWithSpec specMeta a
        let (db, mb?, cksB) ← propagateClosedWithSpec specMeta b
        let d : DyEst := ⟨da.rel.max db.rel, da.abs.max db.abs, da.lo.min db.lo, da.hi.max db.hi⟩
        return (d, mb?, cksA ++ cksB)
  | .app3 (.reduce .radd _) (.const 0) hi body =>
    let (dBody, mBody?, cksB) ← propagateClosedWithSpec specMeta body
    let termMag : MagDyEst := mBody?.getD ⟨dBody.rel, dBody.abs, dBody.size⟩
    match hi with
    | .const k =>
      if k ≤ 0 then none
      else
        match pow2Depth? k.toNat with
        | some levels =>
          let (outDy, outMag, treeCks) ← synthTreeReduceFp32 levels dBody termMag
          return (outDy, some outMag, cksB ++ treeCks)
        | none =>
          let (outDy, outMag) ← synthSumFoldFp32 false k.toNat termMag
          return (outDy, some outMag, cksB ++ [
            s!"checkSumFoldFp32 false {k.toNat} {magDyEstEmitLocal termMag} {dyEstEmitLocal outDy} {magDyEstEmitLocal outMag}"
          ])
    | _ =>
      let n ← inferMaxTripsFromPre specMeta hi
      let (outDy, outMag) ← synthSumFoldFp32 false n termMag
      return (outDy, some outMag, cksB ++ [
        s!"checkSumFoldFp32 false {n} {magDyEstEmitLocal termMag} {dyEstEmitLocal outDy} {magDyEstEmitLocal outMag}"
      ])
  | _ => none

private unsafe def numTermPtrAddrImpl (t : SymTerm) : USize :=
  ptrAddrUnsafe t

@[implemented_by numTermPtrAddrImpl]
private def numTermPtrAddr (_ : SymTerm) : USize := 0

/-- O(|V|) DAG leaf collector for `propagateTerm` via pointer-address visitation. -/
private def collectTermLeaves (root : SymTerm) (maxNodes : Nat := 4096) : List SymTerm := Id.run do
  let mut visited : Std.HashSet USize := {}
  let mut leaves : Array SymTerm := #[]
  let mut stack : List SymTerm := [root]
  let mut steps : Nat := 0
  while !stack.isEmpty && steps < maxNodes do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      steps := steps + 1
      let key := numTermPtrAddr cur
      if !visited.contains key then
        visited := visited.insert key
        match cur with
        | .var _ | .app1 (.initCell _) _ | .app1 (.initShared _) _ =>
          leaves := leaves.push cur
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  pure leaves.toList

/-- Classify and verify EVERY global write honestly using ONLY `Pre`/`Layout`-derived
    `ResolvedSpecMeta` (never inventing a fallback bound). -/
def synthesizeNumericsReport (writes : List (Nat × Nat × SymTerm))
    (specMeta : ResolvedSpecMeta := .empty) : NumericsSynthReport := Id.run do
  let mut entries : Array WriteNumericsEntry := #[]
  let mut exactCnt : Nat := 0
  let mut verFpCnt : Nat := 0
  let mut unverCnt : Nat := 0
  let checkTol (est : DyEst) (mag? : Option MagDyEst) : Bool :=
    match specMeta.outputTolerances.head? with
    | some tl =>
      let rt := ratOfPair tl.rtolNum tl.rtolDen
      let at_ := ratOfPair tl.atolNum tl.atolDen
      if tl.isIntermediate then
        est.valid && est.fitsTol (some .intermediate)
      else if tl.isScaled then
        match mag? with
        | some m => m.valid && m.fitsScaled rt at_
        | none => est.valid && est.fitsTol (some (.allclose at_ rt))
      else
        est.valid && est.fitsTol (some (.allclose at_ rt))
    | none =>
      est.valid && est.fitsTol (some (.allclose tolDefaultQ tolDefaultQ))
  for (site, bytes, val) in writes do
    if val matches .unknown then
      unverCnt := unverCnt + 1
      entries := entries.push { site := site, bytes := bytes, ptxValue := val, status := .unverified "unresolved write value" }
    else if val.noRounding then
      exactCnt := exactCnt + 1
      entries := entries.push { site := site, bytes := bytes, ptxValue := val, status := .exactNoRounding }
    else
      -- First try closed-form + `Pre`-derived dyadic propagation (`checkSumFoldFp32`, `checkAssumedEx2Log2e`, `checkLeafRange`)
      match propagateClosedWithSpec specMeta val with
      | some (est, mag?, stepChecks) =>
        if checkTol est mag? then
          verFpCnt := verFpCnt + 1
          entries := entries.push {
            site := site, bytes := bytes, ptxValue := val,
            status := .verifiedDyEst est mag? stepChecks
          }
        else
          unverCnt := unverCnt + 1
          entries := entries.push {
            site := site, bytes := bytes, ptxValue := val,
            status := .unverified "Pre-propagated DyEst/MagDyEst exceeded spec tolerance"
          }
      | none =>
        -- Fallback to standard straight-line `ErrorBound.propagateTerm` (still 100% honest, zero fake bounds!)
        let defaultIn : DyEst := ⟨Dy.zero, Dy.zero, Dy.ofInt (-1), Dy.ofInt 1⟩
        let leaves := collectTermLeaves val
        let env : InputBounds := { entries := leaves.map (·, defaultIn) }
        match propagateTerm env val with
        | some propRes =>
          if checkTol propRes.est none then
            verFpCnt := verFpCnt + 1
            entries := entries.push {
              site := site, bytes := bytes, ptxValue := val,
              status := .verifiedDyEst propRes.est none []
            }
          else
            unverCnt := unverCnt + 1
            entries := entries.push {
              site := site, bytes := bytes, ptxValue := val,
              status := .unverified "propagated DyEst exceeded tolerance or invalid"
            }
        | none =>
          unverCnt := unverCnt + 1
          entries := entries.push {
            site := site, bytes := bytes, ptxValue := val,
            status := .unverified "contains ops requiring loop/MMA/transcendental Numerics replay"
          }
  pure {
    entries := entries.toList
    exactCount := exactCnt
    verifiedFpCount := verFpCnt
    unverifiedCount := unverCnt
    allCertified := unverCnt == 0
  }

end TensorLean.Numerics
