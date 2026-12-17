import Reconstruct.Numerics.GemmReplay
import TensorLean.Check.Pipeline
import TensorLean.Cert.TensorCoreCertEmit

/-!
# Generic `KernelNumericsSummary` & Full `WriteErrorsFit ℝ` Replay Synthesizer (`TensorLean.Numerics.ReplaySynth`)

Reconstructs the official `Internal/Numerics/WriteFits.lean` multi-stage Tensor-Core floating-point
error replay engine generically from any `PipelineReport` + `ResolvedSpecMeta`:
1. Extracts element precision `mmaTy` (`bf16`/`f16`/`f32`), tile K-depth `tileK`, input ranges
   (`specMeta.inputRanges`), and output tolerances (`specMeta.outputTolerances`).
2. Synthesizes a complete, concrete `KernelNumericsSummary` (`inputViews`, `inputRanges`,
   `wgDefs` [A, B operand boxes], `familyDefs` [`.reduce .msum` tile-K dot product],
   `folds` [loop-carried `mkMmaAccChain` over `N_max` K-tiles], `writes` [final output store
   with optional `cvtData` to output precision]).
3. Computes outward-rounded dyadic error certificates (`dLeaf`/`mLeaf`, `dWide`/`mWide`,
   `dFold`/`mFold`, `dOut`/`mOut`, `writeEst`) and self-verifies EVERY upstream boolean check
   (`checkMagOfDyEst`, `checkCvtFloat`, `checkMagCvt`, `Gemm.checkReduceMsumDot`,
   `Gemm.checkMmaAccFoldDyMag`, `WriteDyEst.Fits`) inside the engine before emitting!
-/

namespace TensorLean.Numerics

open PtxSem.Semantics PtxSem.Symbolic _root_.Spec _root_.Spec.Numerics
open PtxSem.Symbolic.Reconstruct.Numerics
open TensorLean.Check TensorLean.Spec TensorLean.Cert

/-- Self-verified full `KernelNumericsSummary` + `WriteErrorsFit ℝ` replay synthesis bundle. -/
structure GemmReplaySynthResult where
  summary      : KernelNumericsSummary
  mmaTy        : FTy
  outFTy       : FTy
  cvtOutput    : Bool
  tileK        : Nat
  nMax         : Nat
  inLo         : Dy
  inHi         : Dy
  inLoNum      : Int
  inLoDen      : Nat
  inHiNum      : Int
  inHiDen      : Nat
  dLeaf        : DyEst
  mLeaf        : MagDyEst
  dWide        : DyEst
  mWide        : MagDyEst
  dFold        : DyEst
  mFold        : MagDyEst
  dOut         : DyEst
  mOut         : MagDyEst
  writeEst     : WriteDyEst
  inViewAName  : String := "A"
  inViewBName  : String := "B"
  outName      : String
  isScaled     : Bool
  isInterm     : Bool
  rtolNum      : Int
  rtolDen      : Nat
  atolNum      : Int
  atolDen      : Nat
  allChecksOk  : Bool

/-- Build a clean reduced `ℚ` from `(num, den)` (falling back to `den = 1` if `den == 0`). -/
def mkRatSafe (num : Int) (den : Nat) : ℚ :=
  mkRat num (if den == 0 then 1 else den)

/-- Compute an outward-rounded `DyEst` after float rounding to `F` (no `.ftz`). -/
private def fitDyOut (F : FloatFormat) (src : DyEst) : DyEst :=
  let u := Dy.nearestUnit F
  let eta := Dy.flushEta F false
  let rel := roundUpDy (u.add ((Dy.one.add u).mul src.rel))
  let abs := roundUpDy (((Dy.one.add u).mul src.abs).add (eta.add (eta.mul (Dy.one.add rel))))
  ⟨rel, abs, src.lo, src.hi⟩

/-- Compute an outward-rounded `MagDyEst` after float rounding to `F` (no `.ftz`). -/
private def fitMagOut (F : FloatFormat) (src : MagDyEst) : MagDyEst :=
  let u := Dy.nearestUnit F
  let eta := Dy.flushEta F false
  let m := roundUpDy (u.add ((Dy.one.add u).mul src.mag))
  let a := roundUpDy (((Dy.one.add u).mul src.abs).add (eta.add (eta.mul (Dy.one.add m))))
  ⟨m, a, src.magHi⟩

/-- Convert a nonnegative `Dy` into a clean rational `(num, den)` upper bound for standalone
    (no-spec) tolerance certificates. -/
private def dyToUpperRatPair (d : Dy) : Int × Nat :=
  let d' := roundUpDy d
  if d'.m ≤ 0 then (1, 1000000)
  else if d'.e ≥ 0 then
    let v : Nat := d'.m.natAbs * (2 ^ d'.e.toNat)
    (Int.ofNat (max 1 v), 1)
  else
    let sh : Nat := (-d'.e).toNat
    if sh ≤ 24 then
      (Int.ofNat (d'.m.natAbs + 1), 2 ^ sh)
    else
      -- Coarse safe upper bound: ⌈m / 2^(sh - 20)⌉ / 2^20
      let drop := sh - 20
      let step := 2 ^ drop
      let num := (d'.m.natAbs + step - 1) / step
      (Int.ofNat (max 1 num), 2 ^ 20)

/-- Infer input range `(loNum, loDen, hiNum, hiDen)` from `ResolvedSpecMeta.inputRanges`
    (defaulting to `[-1, 1]` when no explicit range is present). -/
private def inferSpecInputRange (specMeta : ResolvedSpecMeta) : Int × Nat × Int × Nat := Id.run do
  let mut bestLo : Int := 0
  let mut bestHi : Int := 0
  let mut found : Bool := false
  for r in specMeta.inputRanges do
    let dLo := if r.loDen == 0 then 1 else r.loDen
    let dHi := if r.hiDen == 0 then 1 else r.hiDen
    -- Floor of lo and ceil of hi as tight integers
    let loInt : Int := if r.loNum ≥ 0 then r.loNum / (dLo : Int) else -((r.loNum.natAbs + dLo - 1) / dLo : Nat)
    let hiInt : Int := if r.hiNum ≥ 0 then ((r.hiNum.natAbs + dHi - 1) / dHi : Nat) else -(r.hiNum.natAbs / dHi : Nat)
    if loInt ≥ -1024 && hiInt ≤ 1024 && loInt ≤ hiInt then
      if !found then
        bestLo := loInt; bestHi := hiInt; found := true
      else
        bestLo := min bestLo loInt
        bestHi := max bestHi hiInt
  if found && bestLo ≤ bestHi && (bestLo != 0 || bestHi != 0) then
    (bestLo, 1, bestHi, 1)
  else
    (-1, 1, 1, 1)

/-- Never shorten a known reduction to fit a tolerance. A partial tile
    needs a separate remainder proof. -/
private def inferTileCount (r : PipelineReport) (tileK : Nat) : Option Nat := do
  let (_, v) ← r.specMeta.sizeConstEqs.find? fun (nm, _) =>
    ["K", "sz.K", "D", "sz.D", "Dk", "sz.Dk"].contains nm
  guard (v > 0 && tileK > 0 && v.toNat % tileK == 0)
  let steps := v.toNat / tileK
  guard (steps ≤ 1024)
  return steps

/-- Build and self-verify one `(mmaTy, outFTy, tileK, nMax)` full `KernelNumericsSummary` replay attempt. -/
private def tryBuildGemmReplay
    (ntid : Nat) (mmaTy outFTy : FTy) (tileK nMax : Nat)
    (inLoNum : Int) (inLoDen : Nat) (inHiNum : Int) (inHiDen : Nat)
    (inViewAName inViewBName outName : String) (tolOpt : Option (Bool × Bool × Int × Nat × Int × Nat)) :
    Option GemmReplaySynthResult :=
  let inW := mmaTy.width
  let outW := outFTy.width
  let cvtOut := outFTy != .f32
  let loQ := mkRatSafe inLoNum inLoDen
  let hiQ := mkRatSafe inHiNum inHiDen
  let loInt : Int := if inLoNum ≥ 0 then inLoNum / (max 1 inLoDen : Int)
                     else -((inLoNum.natAbs + max 1 inLoDen - 1) / max 1 inLoDen : Nat)
  let hiInt : Int := if inHiNum ≥ 0 then ((inHiNum.natAbs + max 1 inHiDen - 1) / max 1 inHiDen : Nat)
                     else -(inHiNum.natAbs / max 1 inHiDen : Nat)
  let inLo : Dy := Dy.ofInt loInt
  let inHi : Dy := Dy.ofInt hiInt
  let dLeaf : DyEst := ⟨Dy.zero, Dy.zero, inLo, inHi⟩
  let mLeaf : MagDyEst := ⟨Dy.zero, Dy.zero, dLeaf.size⟩
  let (dWide, mWide) :=
    if mmaTy == .f32 then (dLeaf, mLeaf)
    else (fitDyOut FloatFormat.fp32 dLeaf, fitMagOut FloatFormat.fp32 mLeaf)

  -- Closed-form MMA fold estimates (matching `Gemm.checkMmaAccFoldDyMag` with T = nMax * 1)
  let sRel := Gemm.mmaStepRelDy tileK
  let sAbs := Gemm.mmaStepAbsDy mmaTy tileK dWide dWide
  let g := Dy.one.add sRel
  let gPow := dyPowUpFuel 20 g nMax
  let mProd := Gemm.mmaProdMagDy (Gemm.mmaEffMag mmaTy mWide) (Gemm.mmaEffMag mmaTy mWide)
  let aProd := Gemm.mmaProdAbsDy (Gemm.mmaEffMag mmaTy mWide) (Gemm.mmaEffMag mmaTy mWide)
  let aStep := (g.mul ((Dy.ofInt tileK).mul aProd)).add sAbs
  let finalMag := roundUpDy ((gPow.mul (Dy.one.add mProd)).sub Dy.one)
  let finalAbs := roundUpDy (((Dy.ofInt nMax).mul gPow).mul aStep)
  let finalHi := roundUpDy ((Dy.ofInt (nMax * tileK)).mul (mWide.magHi.mul mWide.magHi))
  let mFold : MagDyEst := ⟨finalMag, finalAbs, finalHi⟩
  let foldDyAbs := roundUpDy ((finalMag.mul finalHi).add finalAbs)
  let dFold : DyEst := ⟨Dy.zero, foldDyAbs, finalHi.neg, finalHi⟩

  let (dOut, mOut) :=
    if cvtOut then (fitDyOut outFTy.fmt dFold, fitMagOut outFTy.fmt mFold)
    else (dFold, mFold)

  let (isScaled, isInterm, rtolN, rtolD, atolN, atolD) :=
    match tolOpt with
    | some t => t
    | none =>
      let (rn, rd) := dyToUpperRatPair mOut.mag
      let (an, ad) := dyToUpperRatPair mOut.abs
      (true, false, rn, rd, an, ad)

  let tol : _root_.Spec.Tolerance :=
    if isInterm then .intermediate
    else if isScaled then .scaled (mkRatSafe rtolN rtolD) (mkRatSafe atolN atolD)
    else .allclose (mkRatSafe atolN atolD) (mkRatSafe rtolN rtolD)

  let wg0 : ReadDefSummary := {
    group := 0, site := 0, part := 0, depth := 0, indices := [],
    body := .app1 (.initCell inW) (.const 0),
    reads := [{ addr := .const 0, width := inW, span := 1, view := 0 }],
    elems := tileK
  }
  let wg1 : ReadDefSummary := {
    group := 0, site := 0, part := 1, depth := 0, indices := [],
    body := .app1 (.initCell inW) (.const 1),
    reads := [{ addr := .const 1, width := inW, span := 1, view := 1 }],
    elems := tileK
  }
  let wgCallA : SymTerm := .app3 (.wgElemOf 0 0 0) (.var .tid) (.var (.iter 0)) (.var (.bound 0))
  let wgCallB : SymTerm := .app3 (.wgElemOf 0 0 1) (.var .tid) (.var (.iter 0)) (.var (.bound 0))
  let xTerm : SymTerm :=
    if mmaTy == .f32 then wgCallA
    else .app1 (.cvtData none {} (.flt .f32) (.flt mmaTy) .w32 inW) wgCallA
  let yTerm : SymTerm :=
    if mmaTy == .f32 then wgCallB
    else .app1 (.cvtData none {} (.flt .f32) (.flt mmaTy) .w32 inW) wgCallB
  let fd0 : ReadDefSummary := {
    group := 0, site := 0, part := 0, depth := 0, indices := [],
    body := .app3 (.reduce .msum 0) (.const 0) (.const (tileK : ℤ)) (.app2 (.fbin .mul {} .f32) xTerm yTerm),
    reads := [], elems := 0
  }
  let dotCall : SymTerm := .app3 (.familyReadOf 0 0 0) (.var .tid) (.var (.iter 0)) (.const 0)
  let selfCarry : SymTerm := .app2 (.carried 0 0 0) (.var .tid) (iterPack (.var (.iter 0)) 0)
  let fold0 : FoldSummary := {
    group := 0, site := 0, reg := (0, 0), depth := 0,
    thread := .var .tid, init := .const 0,
    update := Gemm.mkMmaAccChain selfCarry [dotCall],
    trips := some (.const (nMax : ℤ)), reads := []
  }
  let accFinal : SymTerm := .app2 (.carried 0 0 0) (.var .tid) (iterPack (.const (nMax : ℤ)) 0)
  let ptxVal : SymTerm :=
    if cvtOut then .app1 (.cvtData none {} (.flt outFTy) (.flt .f32) outW .w32) accFinal
    else accFinal
  let w0 : WriteSummary := {
    site := 0, outputView := 2, outputName := outName, span := 1,
    guard := .const 1, ptxValue := ptxVal, ptxReads := [], tolerance := some tol
  }
  let summary : KernelNumericsSummary := {
    ntid := max 1 ntid,
    inputViews := [
      { position := 0, name := inViewAName, fmt := some mmaTy.fmt, intInfo := none },
      { position := 1, name := inViewBName, fmt := some mmaTy.fmt, intInfo := none }
    ],
    inputRanges := [
      (inViewAName, { lo := loQ, hi := hiQ, negInf := false }),
      (inViewBName, { lo := loQ, hi := hiQ, negInf := false })
    ],
    floatParams := [], intParams := [], sregRanges := [],
    wgDefs := [wg0, wg1], familyDefs := [fd0], folds := [fold0],
    writes := [w0]
  }
  let writeEst : WriteDyEst := .one outFTy.fmt dOut (some mOut)

  -- Self-verify ALL upstream boolean checks inside the engine!
  let cRng : Bool := inLo.leRat loQ && Dy.ratLe hiQ inHi
  let cLeafMag : Bool := checkMagOfDyEst dLeaf mLeaf
  let cWide : Bool :=
    if mmaTy == .f32 then true
    else checkCvtFloat FloatFormat.fp32 dLeaf dWide && checkMagCvt FloatFormat.fp32 mLeaf mWide
  let cDot : Bool := Gemm.checkReduceMsumDot summary fd0 0 0 (tileK : ℤ) mmaTy xTerm yTerm
  let cFold : Bool := Gemm.checkMmaAccFoldDyMag mmaTy tileK nMax 1 dWide dWide mWide mWide mFold dFold
  let cOut : Bool :=
    if cvtOut then checkCvtFloat outFTy.fmt dFold dOut && checkMagCvt outFTy.fmt mFold mOut
    else true
  let cFits : Bool := writeEst.Fits w0.tolerance
  let ok := cRng && cLeafMag && cWide && cDot && cFold && cOut && cFits
  if ok then
    some {
      summary := summary, mmaTy := mmaTy, outFTy := outFTy, cvtOutput := cvtOut,
      tileK := tileK, nMax := nMax, inLo := inLo, inHi := inHi,
      inLoNum := inLoNum, inLoDen := inLoDen, inHiNum := inHiNum, inHiDen := inHiDen,
      dLeaf := dLeaf, mLeaf := mLeaf, dWide := dWide, mWide := mWide,
      dFold := dFold, mFold := mFold, dOut := dOut, mOut := mOut,
      writeEst := writeEst, inViewAName := inViewAName, inViewBName := inViewBName, outName := outName,
      isScaled := isScaled, isInterm := isInterm,
      rtolNum := rtolN, rtolDen := rtolD, atolNum := atolN, atolDen := atolD,
      allChecksOk := true
    }
  else none

/-- Generic entry point: synthesize a self-verified `KernelNumericsSummary` + `WriteErrorsFit ℝ`
    replay bundle for any Tensor-Core kernel (`wgmma` / `tcgen05` / `mma.sync`). -/
def synthesizeGemmReplaySummary (r : PipelineReport) : Option GemmReplaySynthResult := do
  let tc ← r.tensorCore
  if !(tc.hasWgmma || tc.hasTcgen05) then failure
  let mmaTy := inferTensorCoreFTy r
  let tileK := max 1 tc.tileK
  let (inLoNum, inLoDen, inHiNum, inHiDen) := inferSpecInputRange r.specMeta
  let ntid := max 1 r.blockShape.size
  let tmaIns := r.specMeta.tmaLayouts.filter (!·.isOutput)
  let rawA := match tmaIns[0]? with | some l => if l.fieldName.isEmpty then l.varName else l.fieldName | none => "A"
  let rawB := match tmaIns[1]? with | some l => if l.fieldName.isEmpty then l.varName else l.fieldName | none => "B"
  let (inViewAName, inViewBName) := if !rawA.isEmpty && !rawB.isEmpty && rawA != rawB then (rawA, rawB) else ("A", "B")
  let out ← r.specMeta.tmaLayouts.find? (·.isOutput)
  let outName := if out.fieldName.isEmpty then out.varName else out.fieldName
  let outFTy ← if out.elemWidth == .w32 then some FTy.f32
    else if out.elemWidth == mmaTy.width then some mmaTy else none
  let nMax ← inferTileCount r tileK
  let tol := r.specMeta.outputTolerances.find? fun t =>
    t.outField == out.varName || t.outField == outName || s!"output.{t.outField}" == outName
  if tol.isNone && !r.specMeta.outputTolerances.isEmpty then failure
  let tolOpt := tol.map fun t =>
    (t.isScaled, t.isIntermediate, t.rtolNum, t.rtolDen, t.atolNum, t.atolDen)
  tryBuildGemmReplay ntid mmaTy outFTy tileK nMax inLoNum inLoDen inHiNum inHiDen
    inViewAName inViewBName outName tolOpt

end TensorLean.Numerics
