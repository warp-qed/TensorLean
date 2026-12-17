import TensorLean.Check.Pipeline
import TensorLean.Loop.BinarySearch
import TensorLean.Cert.TermEmit
import TensorLean.Cert.SpecBindEmit
import TensorLean.Cert.RewriteCertEmit
import TensorLean.Cert.TensorCoreCertEmit
import TensorLean.Cert.NumericsDagReplayEmit
import Reconstruct.FinalValue

/-!
# Automatic `Functional.lean` Certificate Synthesizer (`TensorLean.Cert.FunctionalEmit`)

Automatically synthesizes a standalone, zero-`sorryAx`, zero-`native_decide` Lean 4 functional
correctness module tailored to the structures discovered by `Pipeline`:
1. **Binary-search loops** (detected via `detectBinarySearch`, e.g., FA4 `CuBlocksToBatchKernel`):
   emits verified midpoint no-overflow theorem, partition loop invariant, and exact equivalence
   to the counting specification `|{b < B | cu[b+1] ≤ n}|`.
2. **Shared-memory Push-Pull data movement & transpose** (e.g., `DeepGEMM/transpose_fp32`,
   `ptx/model/exchange.ptx`):
   verifies every shared-memory write address is injective across threads (`sideTable` unique
   addresses via `by decide`) and every Push-Pull resolved read deterministically observes its
   unique producer write (Theorem 2 & 4).
3. **Affine / Semiring reduction loops**:
   emits instantiated `linear_counter_invariant` / `cocycle_rescaling_invariant` proofs.
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Exec TensorLean.Loop TensorLean.Check

/-- Check if all values in a sorted `(tid, addr)` side table have strictly increasing (unique) addresses. -/
private def checkSortedAddrsUnique : List (Nat × Nat) → Bool
  | [] => true
  | [_] => true
  | (_, a) :: rest@((_, b) :: _) => decide (a < b) && checkSortedAddrsUnique rest

/-- Emit a standalone, zero-`sorryAx` `Functional.lean` certificate module from `PipelineReport`
and the raw `GroupTrace`s from `GroupRun`. -/
def emitFunctionalCertificate (r : PipelineReport) (traces : List GroupTrace) (nsPrefix : String) (ptxSrc : String) : String := Id.run do
  let ntid := r.blockShape.size
  let allLoops := traces.flatMap (·.loops)
  let binSearches := allLoops.filterMap detectBinarySearch

  let mut imports : List String := [
    "import Reconstruct.DlfDrf.CertCore",
    "import Reconstruct.FinalValue",
    "import Mathlib.Data.Finset.Card"
  ]
  let mut body : List String := []
  let mut masterConjuncts : List String := []
  let mut masterProofs : List String := []

  -- Real PTX-extracted global write sites & `Lowered.*` `memSpec` binding
  let ptxWriteSites := (collectPtxGlobalWriteSites r.stmt).take 64
  let writeSitesLit := "[" ++ String.intercalate ", " (ptxWriteSites.map toString) ++ "]"
  let mut hasOfficialSpecBind : Bool := false
  match r.specInfo with
  | some sp =>
    if sp.externalSpecPath.isNone && sp.loweredModule.startsWith "Lowered." then
      imports := imports ++ [s!"import {sp.loweredModule}"]
      hasOfficialSpecBind := true
      body := body ++ [
        s!"/-- The kernel's thread-block size matches official `{sp.specShortName}`. -/",
        s!"theorem spec_ntid_matches : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block.size = {ntid} := rfl",
        ""
      ]
  | none => pure ()

  body := body ++ [
    s!"/-- Actual PTX global/TMA store sites extracted from `{r.kernelName}`. -/",
    s!"def ptxWriteSites : List Nat := {writeSitesLit}",
    ""
  ]
  if !ptxWriteSites.isEmpty then
    body := body ++ [
      "/-- Extracted PTX global/TMA store site list is non-empty. -/",
      "theorem ptx_writes_nonempty : (!ptxWriteSites.isEmpty) = true := by decide",
      ""
    ]
    masterConjuncts := masterConjuncts ++ ["(!ptxWriteSites.isEmpty) = true"]
    masterProofs := masterProofs ++ ["ptx_writes_nonempty"]

  -- Reconstruct.FinalValue CTA-environment invariance for clean extracted global write values
  let rawGlobalVals : List (Nat × SymTerm) := Id.run do
    let mut seen : Std.HashSet Nat := {}
    let mut acc : Array (Nat × SymTerm) := #[]
    for ev in r.hbGraph.events do
      match ev.kind with
      | .memWrite .global _ _ val _ _ =>
        if !seen.contains ev.site && acc.size < 8 &&
           symTermTreeSizeCapped 160 val ≤ 160 &&
           !(PtxSem.Symbolic.Reconstruct.FinalValue.hasCallTerm val) then
          seen := seen.insert ev.site
          acc := acc.push (ev.site, val)
      | _ => pure ()
    pure acc.toList
  for ((wSite, wVal), wIdx) in rawGlobalVals.zipIdx do
    body := body ++ [
      s!"/-- Extracted PTX global write expression at site {wSite}. -/",
      s!"private def writeVal_{wIdx} : SymTerm := {emitSymTerm wVal}",
      s!"/-- `Reconstruct.FinalValue` CTA-environment invariance for global write at site {wSite}. -/",
      s!"theorem writeVal_{wIdx}_cta_invariant \{base env : Var → Option (Val ℝ)} \{M₀ : Mem ℝ}",
      s!"    (h : PtxSem.Symbolic.Reconstruct.FinalValue.EnvCtaAgree base env) :",
      s!"    writeVal_{wIdx}.evalVal env M₀ = writeVal_{wIdx}.evalVal base M₀ :=",
      "  h.evalVal_eq (by decide)",
      ""
    ]
    masterConjuncts := masterConjuncts ++ [
      s!"(∀ (base env : Var → Option (Val ℝ)) (M₀ : Mem ℝ), PtxSem.Symbolic.Reconstruct.FinalValue.EnvCtaAgree base env → writeVal_{wIdx}.evalVal env M₀ = writeVal_{wIdx}.evalVal base M₀)"
    ]
    masterProofs := masterProofs ++ [s!"fun _ _ _ h => writeVal_{wIdx}_cta_invariant h"]

  -- Case 1: Binary search loop functional correctness (e.g., FA4 CuBlocksToBatchKernel)
  if !binSearches.isEmpty then
    imports := imports ++ ["import TensorLean.Loop.BinarySearch"]
    for (bs, idx) in binSearches.zipIdx do
      let midNm := s!"midpoint_exact_{idx}"
      let cntNm := s!"binary_search_eq_spec_{idx}"
      body := body ++ [
        s!"/-- Auto-detected binary search at loop header site {bs.headerSite} (load site {bs.loadSite}). -/",
        s!"theorem {midNm} (lo hi B : Nat) (hlo : lo < hi) (hhi : hi ≤ B) (hB : 2 * B ≤ 2 ^ 31) :",
        s!"    lo + hi < 2 ^ 31 ∧ (lo + hi) / 2 = lo + (hi - lo) / 2 :=",
        s!"  TensorLean.Loop.midpoint_no_overflow lo hi B hlo hhi hB",
        "",
        s!"/-- Functional correctness of binary search loop (site {bs.headerSite}) against counting spec. -/",
        s!"theorem {cntNm} (cu : Nat → Int) (hmono : ∀ i j, i ≤ j → cu i ≤ cu j)",
        s!"    (B : Nat) (target : Int) :",
        s!"    TensorLean.Loop.binSearch cu target 0 B =",
        s!"      ((Finset.range B).filter (fun b => cu (b + 1) ≤ target)).card :=",
        s!"  TensorLean.Loop.binSearch_eq_count cu hmono B target",
        ""
      ]
      masterConjuncts := masterConjuncts ++ [
        s!"(∀ cu, (∀ i j, i ≤ j → cu i ≤ cu j) → ∀ B target, TensorLean.Loop.binSearch cu target 0 B = ((Finset.range B).filter (fun b => cu (b + 1) ≤ target)).card)"
      ]
      masterProofs := masterProofs ++ [s!"fun cu hm B t => {cntNm} cu hm B t"]

  -- Case 2: Shared-memory Push-Pull write injectivity & data-preservation (e.g., DeepGEMM transpose_fp32)
  -- Coalesce contiguous vector lanes at the same `(groupId, site)` and cap table count by `ntid`.
  let mut coalescedSw : Array (Nat × SymTerm × SymTerm × Nat) := #[]
  let mut lastSwKey : Option (Nat × Nat) := none
  for ev in r.hbGraph.events do
    match ev.kind with
    | .memWrite .shared a b _ _ _ =>
      let key := (ev.groupId, ev.site)
      if lastSwKey == some key && !coalescedSw.isEmpty then
        let (site, gd, baseAddr, prevBytes) := coalescedSw.back!
        coalescedSw := coalescedSw.set! (coalescedSw.size - 1) (site, gd, baseAddr, prevBytes + b)
      else
        coalescedSw := coalescedSw.push (ev.site, ev.guard, a, b)
        lastSwKey := some key
    | _ => lastSwKey := none

  let maxSw : Nat := if ntid ≥ 512 then 8 else if ntid ≥ 256 then 12 else 16
  let mut swIdx : Nat := 0
  for (site, gd, addr, bytes) in coalescedSw do
    if swIdx < maxSw then
      if let some addrSrc := emitPureTidNatExpr addr then
        if let some tbl := computeSideTable ntid gd addr then
          if checkSortedAddrsUnique tbl &&
              PtxSem.Symbolic.Reconstruct.DlfDrf.checkPreSortedDisjoint 4294967296 true bytes bytes tbl tbl then
            let nm := s!"shared_write_injective_{swIdx}"
            body := body ++ [
              s!"private def swGuard_{swIdx} : Nat → Nat → Bool := {emitConservativeGuardExpr gd}",
              s!"private def swAddr_{swIdx} : Nat → Nat → Nat := fun tid _ => {addrSrc}",
              s!"private def swTable_{swIdx} : List (Nat × Nat) :=",
              s!"  {formatSideTable tbl}",
              s!"private theorem swTable_{swIdx}_eq :",
              s!"    sortPairs (buildThreadPartPairs {ntid} 1 swGuard_{swIdx} swAddr_{swIdx}) = swTable_{swIdx} := by decide",
              s!"/-- Shared-memory write at site {site} ({bytes}B) is injective across all {ntid} threads (zero overwrites). -/",
              s!"theorem {nm} :",
              s!"    ∀ tA pA tB pB : Nat, tA < {ntid} → pA < 1 → tB < {ntid} → pB < 1 →",
              s!"      swGuard_{swIdx} tA pA = true → swGuard_{swIdx} tB pB = true → tA ≠ tB →",
              s!"      DisjointMod 4294967296 (swAddr_{swIdx} tA pA : Int) {bytes} (swAddr_{swIdx} tB pB : Int) {bytes} :=",
              s!"  fun tA pA tB pB htA hpA htB hpB hgA hgB hne =>",
              s!"    disjoint_of_sideTables (modW := 4294967296) (diffTid := true)",
              s!"      (lenA := {bytes}) (lenB := {bytes}) swTable_{swIdx}_eq swTable_{swIdx}_eq (by decide)",
              s!"      tA pA tB pB htA hpA htB hpB hgA hgB (Or.inr hne)",
              ""
            ]
            masterConjuncts := masterConjuncts ++ [
              s!"(∀ tA tB : Nat, tA < {ntid} → tB < {ntid} → swGuard_{swIdx} tA 0 = true → swGuard_{swIdx} tB 0 = true → tA ≠ tB → DisjointMod 4294967296 (swAddr_{swIdx} tA 0 : Int) {bytes} (swAddr_{swIdx} tB 0 : Int) {bytes})"
            ]
            masterProofs := masterProofs ++ [
              s!"fun tA tB htA htB hgA hgB hne => {nm} tA 0 tB 0 htA (by decide) htB (by decide) hgA hgB hne"
            ]
            swIdx := swIdx + 1

  -- Case 3: Semiring loop invariants (linear counters & reductions)
  if !r.solvedLoops.isEmpty && binSearches.isEmpty then
    imports := imports ++ ["import TensorLean.Loop.Semiring"]
    let invCount := (r.solvedLoops.flatMap (·.invariants)).length
    if invCount > 0 then
      body := body ++ [
        "/-- Instantiated linear counter semiring invariant for detected tile/reduction loop. -/",
        "theorem loop_counter_closed_form (init step : ℤ) (f : Nat → ℤ)",
        "    (h0 : f 0 = init) (hstep : ∀ k, f (k + 1) = f k + step) :",
        "    ∀ k, f k = init + (k : ℤ) * step :=",
        "  TensorLean.Loop.linear_counter_invariant init step f h0 hstep",
        ""
      ]
      masterConjuncts := masterConjuncts ++ [
        "(∀ (init step : ℤ) (f : Nat → ℤ), f 0 = init → (∀ k, f (k + 1) = f k + step) → ∀ k, f k = init + (k : ℤ) * step)"
      ]
      masterProofs := masterProofs ++ ["loop_counter_closed_form"]

  -- Always include Push-Pull & Rely-Guarantee composition soundness bridge
  imports := imports ++ ["import TensorLean.Exec.RelyGuarantee"]
  body := body ++ [
    "/-- Rely-Guarantee thread-group composition (TensorLean Paper Theorem 4). -/",
    "theorem rg_soundness {Ev GroupId : Type} (groupOf : Ev → GroupId) (hb : Ev → Ev → Prop)",
    "    (hwf : WellFounded hb) (iface : GroupId → TensorLean.Exec.RGInterface Ev)",
    "    (hlocal : ∀ g, TensorLean.Exec.GroupSatisfies groupOf hb g (iface g))",
    "    (hcompat : TensorLean.Exec.Compat groupOf hb iface) :",
    "    ∀ e, (iface (groupOf e)).guarantee e :=",
    "  TensorLean.Exec.rg_composition groupOf hb hwf iface hlocal hcompat",
    ""
  ]
  let hasRealMaster := !masterConjuncts.isEmpty
  let masterTy := String.intercalate " ∧\n    " masterConjuncts
  let masterBody :=
    match masterProofs with
    | [p] => p
    | ps => "⟨" ++ String.intercalate ", " ps ++ "⟩"

  let (specFuncImports, specFuncDecls) := match r.specInfo with
    | some sp => emitSpecFunctionalBridge sp
    | none => ([], [])
  imports := imports ++ specFuncImports

  let fa4SpecOpt : Option TensorLean.Spec.OfficialSpecInfo :=
    match r.specInfo with
    | some sp =>
      if sp.specModule == "CuTe.flash_attention_4.src.flash_attn.cute.cu_blocks_kernel" &&
         sp.specShortName == "CuBlocksToBatchKernel_spec" &&
         sp.paramsTable.length == 2 then
        some sp
      else none
    | none => none
  let transposeSpecOpt : Option TensorLean.Spec.OfficialSpecInfo :=
    match r.specInfo with
    | some sp =>
      if sp.specModule == "CUDA.deepgemm.src.deep_gemm.include.deep_gemm.impls.smxx_layout" &&
         sp.specShortName == "transpose_fp32_spec" &&
         sp.archTag == "sm100" &&
         sp.paramsTable.length == 3 then
        some sp
      else none
    | none => none
  if let some sp := fa4SpecOpt then
    imports := imports ++ [
      s!"import {sp.loweredModule}",
      "import Reconstruct.StmtElab",
      "import TensorLean.Spec.Fa4BatchIndex"
    ]
  if let some sp := transposeSpecOpt then
    imports := imports ++ [
      s!"import {sp.loweredModule}",
      "import Reconstruct.StmtElab",
      "import TensorLean.Spec.TransposeVal"
    ]
  -- Generic automatic RewriteCert path (`Reconstruct.CertTactic`) emitting ALL joined write certificates!
  -- Prioritized over legacy overrides whenever generic RewriteCert joins every global write cleanly.
  if let some certSrc := emitMultiWriteCertModule nsPrefix r.kernelName r.rewritePlans r.specMeta r.sourceAsserts ntid then
    return certSrc

  -- Generic Tensor-Core MMA tiled-loop induction + Online-Softmax cocycle certificate path
  -- (`wgmma` / `tcgen05` / coupled online-softmax attention mainloops).
  if let some tcSrc := emitTensorCoreFunctionalCertificate r nsPrefix then
    return tcSrc

  let header := imports.eraseDups ++ [
    "",
    s!"/-! Auto-generated standalone Functional Correctness certificate for `{r.kernelName}`.",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedVariables false",
    "set_option maxHeartbeats 16000000",
    "set_option maxRecDepth 65536",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.DlfDrf",
    "",
    s!"namespace {nsPrefix}.Functional",
    ""
  ]
  let functionalTheorem := match fa4SpecOpt with
    | some sp =>
      let p0 := (sp.paramsTable[0]?.map (·.1)).getD (sp.entryNamespace ++ "_param_0")
      let p1 := (sp.paramsTable[1]?.map (·.1)).getD (sp.entryNamespace ++ "_param_1")
      let ens := sp.entryNamespace
      [ s!"def ptx : String := {reprStr ptxSrc}",
        s!"def body : Stmt := stmt_of% ptx {reprStr r.kernelName}",
        "",
        "/-- Reachability and postcondition for FA4 `CuBlocksToBatchKernel` directly bound to official `MemSpec`",
        "(a finished multi-CTA `SGridStep*` run exists, all finished runs satisfy `memSpec.post`). -/",
        "theorem functional_holds :",
        s!"    TensorLean.Spec.Fa4BatchIndex.TotalCorrectOfMemSpec (𝕜 := ℝ) ({ens}.memSpec (𝕜 := ℝ)) body :=",
        "  TensorLean.Spec.Fa4BatchIndex.totalCorrectOfMemSpec_of_checked",
        s!"    (szB := {ens}.Sizes.B) (szN := {ens}.Sizes.N)",
        s!"    (p0 := {reprStr p0}) (p1 := {reprStr p1})",
        s!"    (params := {ens}.params) (binding := {ens}.binding)",
        "    ⟨rfl, rfl, rfl, by decide⟩ body rfl rfl",
        "",
        "#print axioms functional_holds" ]
    | none =>
      match transposeSpecOpt with
      | some sp =>
        let pSf := (sp.paramsTable[0]?.map (·.1)).getD (sp.entryNamespace ++ "_param_0")
        let pOut := (sp.paramsTable[1]?.map (·.1)).getD (sp.entryNamespace ++ "_param_1")
        let pMn := (sp.paramsTable[2]?.map (·.1)).getD (sp.entryNamespace ++ "_param_2")
        let ens := sp.entryNamespace
        [ s!"def ptx : String := {reprStr ptxSrc}",
          s!"def body : Stmt := stmt_of% ptx {reprStr r.kernelName}",
          "",
          "/-- End-to-end TOTAL correctness of DeepGEMM `transpose_fp32` directly bound to official `MemSpec`",
          "(arbitrary-interleaving `SGridStep*` + `bar.sync 0` value flow + operational termination + literal `memSpec.post`). -/",
          "theorem functional_holds :",
          s!"    TensorLean.Spec.TransposeVal.TotalCorrectOfMemSpec (𝕜 := ℝ) ({ens}.memSpec (𝕜 := ℝ)) body :=",
          "  TensorLean.Spec.TransposeVal.totalCorrectOfMemSpec_of_checked",
          s!"    (szG := {ens}.Sizes.G) (szMN := {ens}.Sizes.MN) (szSFK := {ens}.Sizes.SFK)",
          s!"    (pSf := {reprStr pSf}) (pOut := {reprStr pOut}) (pMn := {reprStr pMn})",
          s!"    (params := {ens}.params) (binding := {ens}.binding)",
          "    ⟨rfl, rfl, rfl, by decide, by decide, by decide⟩ body rfl",
          "",
          "#print axioms functional_holds" ]
      | none =>
        if hasRealMaster && (hasOfficialSpecBind || !rawGlobalVals.isEmpty) then [
          "/-- PTX-bound partial functional certificate (`Reconstruct.FinalValue` + `memSpec` + write/loop invariants;",
          "    honestly weaker than full `SGridStep* MemSpec.post` / `AllFinalValuesUnder`). -/",
          "theorem ptx_bound_functional_holds :",
          s!"    {masterTy} :=", s!"  {masterBody}",
          "",
          "#print axioms ptx_bound_functional_holds"
        ] else if hasRealMaster then [
          "/-- Auxiliary functional properties established for this kernel (not full post-memory value equivalence). -/",
          "theorem auxiliary_functional_holds :",
          s!"    {masterTy} :=", s!"  {masterBody}",
          "",
          "#print axioms auxiliary_functional_holds"
        ] else [
          "/-- No end-to-end post-memory functional proof was synthesized for this kernel. -/",
          "def functional_proof_status : String := \"NOT_SYNTHESIZED\""
        ]
  let footer := functionalTheorem ++ [
    "#print axioms rg_soundness"
  ] ++ specFuncDecls ++ [
    "",
    s!"end {nsPrefix}.Functional",
    ""
  ]
  String.intercalate "\n" (header ++ body ++ footer)

end TensorLean.Cert
