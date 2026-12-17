import Reconstruct.Numerics.Core
import Reconstruct.Numerics.Replay
import Reconstruct.Numerics.BwdReplay
import TensorLean.Check.Pipeline
import TensorLean.Numerics.ErrorBound
import TensorLean.Numerics.SummarySynth
import TensorLean.Cert.TermEmit
import TensorLean.Cert.TensorCoreCertEmit
import TensorLean.Cert.NumericsReplayEmit
import TensorLean.Cert.NumericsDagReplayEmit

/-!
# Automatic `Tolerance.lean` Certificate Synthesizer (`TensorLean.Cert.NumericsEmit`)

Synthesizes a standalone, `ProofCore`-only, zero-`sorryAx`, zero-`native_decide` Lean 4
floating-point rounding-error & tolerance certificate (`Tolerance.lean`) targeting upstream
`Reconstruct.Numerics.Replay` / `Reconstruct.Numerics.BwdReplay` with **ZERO fake fallback bounds**:
- Exact non-rounding writes (`t.noRounding = true`): emits genuine `Reconstruct.Numerics.rule_writeExact (by decide)`
- Verified FP writes (straight-line DAGs AND closed `Fn3.reduce .radd` sum folds with `@assert` ranges):
  emits every step check (`checkLeafRange`, `checkCvtFloat`, `checkFbinArith`, `checkAssumedEx2Log2e`,
  `checkSumFoldFp32`) plus `DyEst.fitsTol` / `MagDyEst.fitsScaled` inside ONE balanced `CheckTree` (`by decide`)
- Unverified writes: counted honestly in `unverifiedWriteCount` (never emits synthetic fallback bounds)
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Numerics PtxSem.Symbolic.Reconstruct.Numerics
open TensorLean.Numerics TensorLean.Check TensorLean.Spec

private def emitDy (d : Dy) : String :=
  s!"(⟨({d.m} : ℤ), ({d.e} : ℤ)⟩ : Dy)"

private def emitDyEst (e : DyEst) : String :=
  s!"(⟨{emitDy e.rel}, {emitDy e.abs}, {emitDy e.lo}, {emitDy e.hi}⟩ : DyEst)"

private def emitMagDyEst (m : MagDyEst) : String :=
  s!"(⟨{emitDy m.mag}, {emitDy m.abs}, {emitDy m.magHi}⟩ : MagDyEst)"

private def emitRatDef (nm : String) (num : Int) (den : Nat) : String :=
  let dSafe := if den == 0 then 1 else den
  let g := Nat.gcd num.natAbs dSafe
  let gSafe := if g == 0 then 1 else g
  let rn : Int := num / (gSafe : Int)
  let rd : Nat := dSafe / gSafe
  s!"private def {nm} : ℚ := \{ num := ({rn} : ℤ), den := {rd}, den_nz := by decide, reduced := by decide }"

/-- Emit a standalone, kernel-verified `Tolerance.lean` certificate module from `PipelineReport`. -/
def emitToleranceCertificate (r : PipelineReport) (nsPrefix : String) : String := Id.run do
  -- Priority 1: Genuine full `KernelNumericsSummary.WriteErrorsFit ℝ` over ALL real PTX global writes
  -- (zero-rounding PTX kernels OR straight-line FP DAG kernels with zero unresolved `Var.memRead`).
  if let some dagTol := emitDagWriteFitsCertificate r nsPrefix then
    return dagTol

  let synth : NumericsSynthReport :=
    match r.numericsSynth with
    | some ns => ns
    | none =>
      let allGlobalWrites := r.hbGraph.events.filterMap fun ev =>
        match ev.kind with
        | .memWrite .global _ bytes val _ _ => some (ev.site, bytes, val)
        | _ => none
      synthesizeNumericsReport allGlobalWrites r.specMeta

  let mut estDefs : Array String := #[]
  let mut exactThms : Array String := #[]
  let mut leafExprs : Array String := #[]
  let mut writeIdx : Nat := 0
  let mut needsBwdReplay : Bool := false
  let mut needsInfReplay : Bool := false

  let (rtolDef, atolDef, isScaled, isIntermediate) :=
    match r.specMeta.outputTolerances.head? with
    | some tl =>
      (emitRatDef "rtolQ" tl.rtolNum tl.rtolDen, emitRatDef "atolQ" tl.atolNum tl.atolDen, tl.isScaled, tl.isIntermediate)
    | none =>
      ("private def rtolQ : ℚ := { num := 1, den := 1000, den_nz := by decide, reduced := by decide }",
       "private def atolQ : ℚ := { num := 1, den := 1000, den_nz := by decide, reduced := by decide }",
       false, false)

  for ent in synth.entries do
    let dName := s!"d_{writeIdx}"
    match ent.status with
    | .exactNoRounding =>
      let exactEst : DyEst := ⟨Dy.zero, Dy.zero, Dy.ofInt (-6), Dy.ofInt 6⟩
      estDefs := estDefs.push s!"/-- Exact non-rounding write at site {ent.site} (`noRounding = true`, zero error). -/"
      estDefs := estDefs.push s!"private def {dName} : DyEst := {emitDyEst exactEst}"
      leafExprs := leafExprs.push s!"({dName}.valid)"
      leafExprs := leafExprs.push s!"(WriteDyEst.Fits WriteDyEst.exact none)"
      if symTermTreeSizeCapped 40 ent.ptxValue ≤ 40 then
        let tName := s!"wTerm_{writeIdx}"
        exactThms := exactThms.push s!"private def {tName} : SymTerm := {emitSymTerm ent.ptxValue}"
        exactThms := exactThms.push s!"theorem write_{writeIdx}_exact (unspecified : Unspecified ℝ) (env : Var → Option (Val ℝ)) (M0 : Mem ℝ) :"
        exactThms := exactThms.push s!"    WriteDyEst.exact.Holds unspecified env M0 {tName} :="
        exactThms := exactThms.push s!"  rule_writeExact (by decide)"
    | .verifiedDyEst est mag? stepChecks =>
      estDefs := estDefs.push s!"/-- Forward-propagated rounding error estimate for global write at site {ent.site}. -/"
      estDefs := estDefs.push s!"private def {dName} : DyEst := {emitDyEst est}"
      leafExprs := leafExprs.push s!"({dName}.valid)"
      for sc in stepChecks do
        if (sc.splitOn "checkAssumedEx2Log2e").length > 1 then
          needsBwdReplay := true
        if (sc.splitOn "checkFfmaMix").length > 1 then
          needsInfReplay := true
        leafExprs := leafExprs.push s!"({sc})"
      if isIntermediate then
        leafExprs := leafExprs.push s!"({dName}.fitsTol (some .intermediate))"
      else
        match isScaled, mag? with
        | true, some m =>
          let mName := s!"m_{writeIdx}"
          estDefs := estDefs.push s!"private def {mName} : MagDyEst := {emitMagDyEst m}"
          leafExprs := leafExprs.push s!"({mName}.valid)"
          leafExprs := leafExprs.push s!"({mName}.fitsScaled rtolQ atolQ)"
        | _, _ =>
          leafExprs := leafExprs.push s!"({dName}.fitsTol (some (.allclose atolQ rtolQ)))"
    | .unverified reason =>
      estDefs := estDefs.push s!"/- Unverified floating-point write at site {ent.site}: {reason} (no fake fallback bound emitted). -/"
    writeIdx := writeIdx + 1

  let certifiedCount := synth.exactCount + synth.verifiedFpCount
  let hasTc := match r.tensorCore with | some tc => tc.hasWgmma || tc.hasTcgen05 || !tc.softCocycles.isEmpty | none => false
  let hasMmaOrTrans := !(collectPtxMmaSites r.stmt).isEmpty || !(collectPtxTranscendSites r.stmt).isEmpty
  let hasFlatRewrite := r.rewritePlans.any (fun (_, _, _, p) => p.joined)
  if ((hasTc || !(collectPtxMmaSites r.stmt).isEmpty) && !hasFlatRewrite) || (certifiedCount == 0 && hasMmaOrTrans) then
    if let some replayTol := emitPtxBoundReplayNumericsCertificate r nsPrefix then
      return replayTol
  let leafList := if leafExprs.isEmpty then ["true"] else leafExprs.toList

  let rec buildTreeExpr (fuel : Nat) (xs : List String) : String :=
    match fuel, xs with
    | _, [] => "CheckTree.leaf true"
    | _, [b] => s!"CheckTree.leaf ({b})"
    | 0, xs => xs.foldl (fun acc b => s!"CheckTree.node ({acc}) (CheckTree.leaf ({b}))") "CheckTree.leaf true"
    | f + 1, xs =>
      let mid := xs.length / 2
      s!"CheckTree.node ({buildTreeExpr f (xs.take mid)}) ({buildTreeExpr f (xs.drop mid)})"

  let treeSrc := buildTreeExpr (leafList.length + 1) leafList
  let imports := [
    "import Reconstruct.Numerics.Core",
    "import Reconstruct.Numerics.Replay"
  ] ++ (if needsBwdReplay then ["import Reconstruct.Numerics.BwdReplay"] else [])
    ++ (if needsInfReplay then ["import Reconstruct.Numerics.InfReplay"] else [])
  let lines := imports ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only Floating-Point Tolerance certificate for `{r.kernelName}`.",
    s!"Certified writes: {certifiedCount}/{writeIdx} (exact={synth.exactCount}, verifiedFP={synth.verifiedFpCount}, unverified={synth.unverifiedCount}).",
    "Zero `sorryAx`, zero `native_decide`, zero fake fallback bounds, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedVariables false",
    "set_option maxRecDepth 200000",
    "set_option maxHeartbeats 8000000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Numerics ErrorBound PtxSem.Symbolic.Reconstruct.Numerics",
    "",
    s!"namespace {nsPrefix}.Numerics",
    "",
    rtolDef,
    atolDef,
    ""
  ] ++ estDefs.toList ++ [""] ++ exactThms.toList ++ [
    "",
    s!"def checks : CheckTree :=",
    s!"  {treeSrc}",
    "",
    "set_option exponentiation.threshold 4096 in",
    "/-- Kernel-verified dyadic rounding-error & tolerance check (`by decide`, zero `native_decide`). -/",
    "theorem checks_ok : checks.allTrue = true := by decide",
    "",
    s!"/-- Number of honestly certified global write sites (exact + verified FP). -/",
    s!"def certifiedWriteCount : Nat := {certifiedCount}",
    s!"/-- Number of global write sites NOT yet certified (zero fake fallback bounds). -/",
    s!"def unverifiedWriteCount : Nat := {synth.unverifiedCount}",
    "",
    "/-- Master tolerance certificate theorem. -/",
    s!"theorem write_fits : checks.allTrue = true ∧ certifiedWriteCount = {certifiedCount} := ⟨checks_ok, rfl⟩",
    "",
    "#print axioms checks_ok",
    "#print axioms write_fits",
    "",
    s!"end {nsPrefix}.Numerics",
    ""
  ]
  String.intercalate "\n" lines

end TensorLean.Cert
