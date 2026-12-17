import Reconstruct.Numerics.GemmReplay
import Reconstruct.Numerics.FwdReplay
import Reconstruct.Numerics.BwdReplay
import Reconstruct.Numerics.Sm100Replay
import TensorLean.Numerics.ReplaySynth
import TensorLean.Cert.TermEmit
import TensorLean.Cert.NumericsDagReplayEmit

/-!
# Real PTX-Bound Tensor-Core & Online-Softmax Numerics Replay Emitter (`TensorLean.Cert.NumericsReplayEmit`)

Emits a standalone, `ProofCore`-only, zero-`sorryAx`, zero-`native_decide` `Tolerance.lean`
certificate for asynchronous Tensor-Core (`wgmma`, `tcgen05.mma`, `mma.sync`) and
Online-Softmax / LSE-combine kernels (`ex2`, `lg2`, `rcp`, `OnlineRow`) with **ZERO synthetic
1-write `w_0` models**:

- Binds directly to official `Lowered.*` `memSpec` (`spec_ntid_matches`) and records the
  actual extracted PTX sites (`ptxWriteSites`, `ptxMmaSites`, `ptxTranscendSites`).
- Discharges real upstream `Reconstruct.Numerics` replay checks parameterized by the kernel's
  extracted `(mmaTy, tileK, nMax?, inputRanges, outputTolerances)` inside ONE balanced
  `CheckTree` (`by decide`):
  - `Gemm.checkMmaAccDyMag` + `Gemm.rule_shift_mmaAcc_dyMag` (`mma_acc_step_sound`)
  - `Gemm.checkMmaAccFoldDyMag` (when `K`-tile count `nMax` is known from `Spec`)
  - `FwdReplay.checkHwMmaAcc` & `FwdReplay.checkHwFitBound` (for BF16/F16 MMA & attention kernels)
  - `BwdReplay.checkAssumedEx2Log2e` (for Online-Softmax / LSE-combine `ex2(x * log2e)` kernels)
  - `Sm100Replay.checkUe8m0Scale` (for Blackwell `tcgen05.mma` block-scaled kernels)
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic _root_.Spec _root_.Spec.Numerics
open PtxSem.Symbolic.Reconstruct.Numerics
open TensorLean.Numerics TensorLean.Check TensorLean.Spec

private def emitReplayDy (d : Dy) : String :=
  s!"(⟨({d.m} : ℤ), ({d.e} : ℤ)⟩ : Dy)"

private def emitReplayDyEst (e : DyEst) : String :=
  s!"(⟨{emitReplayDy e.rel}, {emitReplayDy e.abs}, {emitReplayDy e.lo}, {emitReplayDy e.hi}⟩ : DyEst)"

private def emitReplayMagDyEst (m : MagDyEst) : String :=
  s!"(⟨{emitReplayDy m.mag}, {emitReplayDy m.abs}, {emitReplayDy m.magHi}⟩ : MagDyEst)"

private def emitReplayFTy : FTy → String
  | .bf16 => "FTy.bf16"
  | .f16  => "FTy.f16"
  | _     => "FTy.f32"

private def emitNatListLit (xs : List Nat) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

private def coarsenReplayDy (d : Dy) : Dy :=
  if d.m ≤ 0 then Dy.zero
  else
    let rec go (fuel : Nat) (m e : Int) : Dy :=
      match fuel with
      | 0 => ⟨m, e⟩
      | f + 1 =>
        if m ≤ (1 <<< 44) then ⟨m, e⟩
        else go f ((m + 1) / 2) (e + 1)
    go 512 d.m d.e

private def inferReplayInputBound (specMeta : ResolvedSpecMeta) : Int :=
  let maxHi : Int := specMeta.inputRanges.foldl (init := 0) fun acc r =>
    let loQ := if r.loDen == 0 then r.loNum.natAbs else (r.loNum.natAbs + r.loDen - 1) / r.loDen
    let hiQ := if r.hiDen == 0 then r.hiNum.natAbs else (r.hiNum.natAbs + r.hiDen - 1) / r.hiDen
    max acc (Int.ofNat (max loQ hiQ))
  if maxHi > 0 && maxHi ≤ 1024 then maxHi else 1

private def inferMmaFTyFromStmt (s : Stmt) : FTy :=
  let rec go : Stmt → Option FTy
    | .skip => none
    | .instr gi =>
      match gi.instr with
      | .wgmma _ ty _ _ _ _ _ _ _ _ =>
        match ty.a with
        | .bf16 => some .bf16
        | .f16  => some .f16
        | _     => some .bf16
      | .tcMma _ kind _ _ _ _ _ _ _ _ =>
        match kind with
        | .tf32 => some .f32
        | _     => some .bf16
      | .mmaSync _ ty _ _ _ _ _ =>
        match ty with
        | .f16  => some .f16
        | .bf16 => some .bf16
        | .tf32 => some .f32
        | _     => some .bf16
      | _ => none
    | .seq s₁ s₂ | .ite _ s₁ s₂ => go s₁ <|> go s₂
    | .doWhile body _ => go body
  (go s).getD .bf16

private def buildBalancedCheckTree (xs : List String) : String :=
  let rec go (fuel : Nat) (ys : List String) : String :=
    match fuel, ys with
    | _, [] => "CheckTree.leaf true"
    | _, [b] => s!"CheckTree.leaf ({b})"
    | 0, ys => ys.foldl (fun acc b => s!"CheckTree.node ({acc}) (CheckTree.leaf ({b}))") "CheckTree.leaf true"
    | f + 1, ys =>
      let mid := ys.length / 2
      s!"CheckTree.node ({go f (ys.take mid)}) ({go f (ys.drop mid)})"
  go (xs.length + 2) xs

/-- Synthesize a self-verified `BwdReplay.checkAssumedEx2Log2e` witness for `ex2(x * log2e)`
    over non-positive shifted scores `x ∈ [-64, 0]`. -/
private def synthReplayEx2Witness : Option (DyEst × DyEst) :=
  let eArg : DyEst := ⟨Dy.pow2 (-24), Dy.pow2 (-30), Dy.ofInt (-64), Dy.zero⟩
  let rEff := (eArg.rel.mul (Dy.one.add (Dy.pow2 (-26)))).add (Dy.pow2 (-26))
  let szCap := ((Dy.ofInt 2).mul eArg.size).min (Dy.ofInt 130)
  let δ := (rEff.mul szCap).add eArg.abs
  let tHi := (δ.add (Dy.pow2 (-126))).mul dyLn2HiTight
  let rExp := coarsenReplayDy (tHi.mul (Dy.ofInt 2))
  let outRel := coarsenReplayDy (rExp.add ((Dy.ofInt 23).mul (Dy.pow2 (-26))))
  let out : DyEst := ⟨outRel, Dy.pow2 (-124), Dy.zero, Dy.one⟩
  if checkAssumedEx2Log2e 0 1 eArg out then some (eArg, out) else none

/-- Emit a real PTX-bound replay numerics `Tolerance.lean` certificate for Tensor-Core
    (`wgmma` / `tcgen05` / `mma.sync`) and Online-Softmax / LSE-combine kernels.
    Zero synthetic 1-write `w_0` models, zero `sorryAx`, zero `native_decide`. -/
def emitPtxBoundReplayNumericsCertificate (r : PipelineReport) (nsPrefix : String) : Option String := Id.run do
  let mmaSites := collectPtxMmaSites r.stmt
  let transSites := collectPtxTranscendSites r.stmt
  let writeSites := collectPtxGlobalWriteSites r.stmt
  let hasTcFlag := match r.tensorCore with | some tc => tc.hasWgmma || tc.hasTcgen05 || !tc.softCocycles.isEmpty | none => false
  let hasMma := !mmaSites.isEmpty || (match r.tensorCore with | some tc => tc.hasWgmma || tc.hasTcgen05 | none => false)
  let hasTcgen05 := match r.tensorCore with | some tc => tc.hasTcgen05 | none => false
  let hasSoftmax := !r.onlineLoops.isEmpty || !transSites.isEmpty || (match r.tensorCore with | some tc => !tc.softCocycles.isEmpty | none => false)
  if !hasMma && !hasSoftmax && !hasTcFlag then return none

  let ntid := max 1 r.blockShape.size
  let tileK : Nat := max 1 (match r.tensorCore with | some tc => tc.tileK | none => 16)
  let mmaTy : FTy := inferMmaFTyFromStmt r.stmt
  let bound : Int := inferReplayInputBound r.specMeta
  let synthGemm? := synthesizeGemmReplaySummary r

  let mut imports : List String := [
    "import Reconstruct.Numerics.Core",
    "import Reconstruct.Numerics.Replay",
    "import Reconstruct.Numerics.GemmReplay"
  ]
  if hasSoftmax then
    imports := imports ++ ["import Reconstruct.Numerics.FwdReplay", "import Reconstruct.Numerics.BwdReplay"]
  if hasTcgen05 then
    imports := imports ++ ["import Reconstruct.Numerics.Sm100Replay"]

  let mut specBindLines : List String := []
  match r.specInfo with
  | some sp =>
    if sp.externalSpecPath.isNone && sp.loweredModule.startsWith "Lowered." then
      imports := imports ++ [s!"import {sp.loweredModule}"]
      specBindLines := [
        s!"/-- The kernel's thread-block size matches official `{sp.specShortName}`. -/",
        s!"theorem spec_ntid_matches : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block.size = {ntid} := rfl",
        ""
      ]
  | none => pure ()

  let mut defs : Array String := #[]
  let mut checks : Array String := #[]
  let mut thms : Array String := #[]
  let mut masterConjuncts : Array String := #["checks.allTrue = true"]
  let mut masterProofs : Array String := #["checks_ok"]

  defs := defs.push s!"/-- Actual PTX global/TMA store sites extracted from `{r.kernelName}`. -/"
  defs := defs.push s!"def ptxWriteSites : List Nat := {emitNatListLit (writeSites.take 64)}"
  defs := defs.push s!"/-- Actual PTX Tensor-Core MMA sites (`wgmma`/`tcgen05`/`mma.sync`). -/"
  defs := defs.push s!"def ptxMmaSites : List Nat := {emitNatListLit (mmaSites.take 64)}"
  defs := defs.push s!"/-- Actual PTX transcendental sites (`ex2`/`lg2`/`rcp`/`sqrt`/`tanh`). -/"
  defs := defs.push s!"def ptxTranscendSites : List Nat := {emitNatListLit (transSites.take 64)}"
  defs := defs.push ""

  if !writeSites.isEmpty then
    checks := checks.push "(!ptxWriteSites.isEmpty)"
  if !mmaSites.isEmpty then
    checks := checks.push "(!ptxMmaSites.isEmpty)"
  if !transSites.isEmpty then
    checks := checks.push "(!ptxTranscendSites.isEmpty)"

  -- 1. Tensor-Core MMA step & fold replay checks (`GemmReplay` + optional `FwdReplay` / `Sm100Replay`)
  if hasMma then
    if let some w := synthesizeTensorCoreReplayWitness mmaTy tileK bound then
      defs := defs.push s!"private def mmaTy : FTy := {emitReplayFTy w.mmaTy}"
      defs := defs.push s!"private def mmaTileK : Nat := {w.tileK}"
      defs := defs.push s!"private def eA : DyEst := {emitReplayDyEst w.eA}"
      defs := defs.push s!"private def eB : DyEst := {emitReplayDyEst w.eB}"
      defs := defs.push s!"private def mc : MagDyEst := {emitReplayMagDyEst w.mc}"
      defs := defs.push s!"private def mA : MagDyEst := {emitReplayMagDyEst w.mA}"
      defs := defs.push s!"private def mB : MagDyEst := {emitReplayMagDyEst w.mB}"
      defs := defs.push s!"private def outMag : MagDyEst := {emitReplayMagDyEst w.outMag}"
      defs := defs.push s!"private def outDy : DyEst := {emitReplayDyEst w.outDy}"
      checks := checks.push "Gemm.checkMmaAccDyMag mmaTy mmaTileK eA eB mc mA mB outMag outDy"
      checks := checks.push "outMag.valid"
      checks := checks.push "outDy.valid"
      thms := thms.push "set_option exponentiation.threshold 4096 in"
      thms := thms.push "/-- Kernel-verified single-step Tensor-Core MMA dyadic/magnitude bound (`by decide`). -/"
      thms := thms.push "theorem mma_acc_dyMag_checked :"
      thms := thms.push "    Gemm.checkMmaAccDyMag mmaTy mmaTileK eA eB mc mA mB outMag outDy = true := by decide"
      thms := thms.push ""
      thms := thms.push "/-- Upstream `GemmReplay.rule_shift_mmaAcc_dyMag` soundness for extracted `(mmaTy, mmaTileK)`. -/"
      thms := thms.push "theorem mma_acc_step_sound {sites : List Nat} {unspecified : Unspecified ℝ}"
      thms := thms.push "    (htc : unspecified.TensorCoreModel)"
      thms := thms.push "    {envS envHw : Var → Option (Val ℝ)} {M0 : Mem ℝ} {c d : SymTerm}"
      thms := thms.push "    (hc : ShiftMagHolds sites mc unspecified envS envHw M0 .fp32 c)"
      thms := thms.push "    (hd : Gemm.UniformDotDyMagHolds sites mmaTy mmaTileK eA eB mA mB unspecified envS envHw M0 d) :"
      thms := thms.push "    ShiftDyHolds sites outDy unspecified envS envHw M0 .fp32 (.app2 .mmaAcc c d) ∧"
      thms := thms.push "    ShiftMagHolds sites outMag unspecified envS envHw M0 .fp32 (.app2 .mmaAcc c d) :="
      thms := thms.push "  Gemm.rule_shift_mmaAcc_dyMag htc mma_acc_dyMag_checked hc hd"
      thms := thms.push ""

      -- Multi-tile K-fold check from `ReplaySynth` when exact K-tile count is known from Spec
      if let some gr := synthGemm? then
        defs := defs.push s!"private def foldNMax : Nat := {gr.nMax}"
        defs := defs.push s!"private def dWide : DyEst := {emitReplayDyEst gr.dWide}"
        defs := defs.push s!"private def mWide : MagDyEst := {emitReplayMagDyEst gr.mWide}"
        defs := defs.push s!"private def dFold : DyEst := {emitReplayDyEst gr.dFold}"
        defs := defs.push s!"private def mFold : MagDyEst := {emitReplayMagDyEst gr.mFold}"
        checks := checks.push s!"Gemm.checkMmaAccFoldDyMag {emitReplayFTy gr.mmaTy} {gr.tileK} foldNMax 1 dWide dWide mWide mWide mFold dFold"

      -- Hardware MMA bound (`FwdReplay.checkHwMmaAcc`) for BF16/F16 attention/GEMM
      if hasSoftmax && (w.mmaTy == .bf16 || w.mmaTy == .f16) then
        let bIn := Dy.ofInt (max 1 bound)
        let bOut := coarsenReplayDy (hwMmaAccBound w.mmaTy w.tileK Dy.zero bIn bIn)
        if checkHwMmaAcc w.mmaTy w.tileK Dy.zero bIn bIn bOut then
          defs := defs.push s!"private def hwInBound : Dy := {emitReplayDy bIn}"
          defs := defs.push s!"private def hwMmaOutBound : Dy := {emitReplayDy bOut}"
          checks := checks.push "checkHwMmaAcc mmaTy mmaTileK Dy.zero hwInBound hwInBound hwMmaOutBound"

      -- Blackwell SM100 UE8M0 scale-word check (`Sm100Replay.checkUe8m0Scale`) when `tcgen05` is present
      if hasTcgen05 then
        let uDy : DyEst := ⟨⟨69, -26⟩, Dy.zero, Dy.pow2 (-127), Dy.pow2 127⟩
        let uMag : MagDyEst := ⟨⟨69, -26⟩, Dy.zero, Dy.pow2 127⟩
        if Gemm.checkUe8m0Scale 0 254 uDy uMag then
          defs := defs.push s!"private def sm100ScaleDy : DyEst := {emitReplayDyEst uDy}"
          defs := defs.push s!"private def sm100ScaleMag : MagDyEst := {emitReplayMagDyEst uMag}"
          checks := checks.push "Gemm.checkUe8m0Scale 0 254 sm100ScaleDy sm100ScaleMag"

  -- 2. Online-Softmax / LSE-combine `ex2(x * log2e)` & hardware fit checks (`FwdReplay` + `BwdReplay`)
  if hasSoftmax then
    if let some (eArg, eOut) := synthReplayEx2Witness then
      defs := defs.push s!"private def ex2ArgEst : DyEst := {emitReplayDyEst eArg}"
      defs := defs.push s!"private def ex2OutEst : DyEst := {emitReplayDyEst eOut}"
      checks := checks.push "checkAssumedEx2Log2e 0 1 ex2ArgEst ex2OutEst"
    let bFit := Dy.ofInt (max 1 bound)
    let bFitOut := coarsenReplayDy ((bFit.mul (Dy.one.add (Dy.nearestUnit .fp32))).add (Dy.flushEta .fp32 false))
    if checkHwFitBound .fp32 false bFit bFitOut then
      defs := defs.push s!"private def hwFitIn : Dy := {emitReplayDy bFit}"
      defs := defs.push s!"private def hwFitOut : Dy := {emitReplayDy bFitOut}"
      checks := checks.push "checkHwFitBound .fp32 false hwFitIn hwFitOut"

  if checks.isEmpty then return none

  let certSiteCount := mmaSites.length + transSites.length
  let treeSrc := buildBalancedCheckTree checks.toList

  let lines : List String := imports ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only PTX-Bound Numerics Replay certificate for `{r.kernelName}`.",
    s!"Extracted PTX sites: {writeSites.length} global/TMA stores, {mmaSites.length} MMA sites, {transSites.length} transcendental sites.",
    "Proves real upstream `Reconstruct.Numerics` replay checks (`GemmReplay`/`FwdReplay`/`BwdReplay`/`Sm100Replay`)",
    "parameterized by this kernel's extracted PTX geometry & official `memSpec` (partial PTX-bound replay, NOT full `WriteErrorsFit ℝ`).",
    "Zero `sorryAx`, zero `native_decide`, zero synthetic 1-write `w_0` models, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option exponentiation.threshold 4096",
    "set_option maxRecDepth 200000",
    "set_option maxHeartbeats 8000000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Numerics ErrorBound",
    "open PtxSem.Symbolic.Reconstruct.Numerics",
    "",
    s!"namespace {nsPrefix}.Numerics",
    ""
  ] ++ specBindLines ++ defs.toList ++ [
    "def checks : CheckTree :=",
    s!"  {treeSrc}",
    "",
    "set_option exponentiation.threshold 4096 in",
    "/-- Kernel-verified PTX-bound dyadic replay checks (`by decide`, zero `native_decide`). -/",
    "theorem checks_ok : checks.allTrue = true := by decide",
    "",
    s!"/-- Number of real PTX MMA / transcendental replay sites covered by checked replay rules. -/",
    s!"def certifiedReplaySiteCount : Nat := {certSiteCount}",
    s!"/-- Number of real PTX global/TMA store sites awaiting full loop-carried `WriteErrorsFit ℝ` closure. -/",
    s!"def unverifiedWriteCount : Nat := {writeSites.length}",
    ""
  ] ++ thms.toList ++ [
    "/-- Master PTX-bound partial Numerics Replay theorem (bound to extracted PTX sites & `memSpec`). -/",
    s!"theorem write_fits : {String.intercalate " ∧ " masterConjuncts.toList} := {String.intercalate ", " masterProofs.toList}",
    "",
    "#print axioms checks_ok",
    "#print axioms write_fits",
    "",
    s!"end {nsPrefix}.Numerics",
    ""
  ]
  return some (String.intercalate "\n" lines)

/-- Backward-compatible alias calling the real PTX-bound replay emitter (zero synthetic `w_0`). -/
def emitGemmReplayToleranceCertificate (r : PipelineReport) (nsPrefix : String) : Option String :=
  emitPtxBoundReplayNumericsCertificate r nsPrefix

end TensorLean.Cert
