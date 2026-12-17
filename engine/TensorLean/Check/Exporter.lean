import TensorLean.Check.Pipeline
import TensorLean.Spec.AttentionRow
import TensorLean.Spec.AttentionBatchLse
import TensorLean.Cert.DrfEmit
import TensorLean.Cert.DlfEmit
import TensorLean.Cert.FootprintEmit
import TensorLean.Cert.NumericsEmit
import TensorLean.Cert.FunctionalEmit
import TensorLean.Cert.GenericValEmit
import TensorLean.Cert.SpecBindEmit
import TensorLean.Cert.StructuralEmit
import TensorLean.Cert.DisproofEmit

/-!
# Lean 4 Proof Package Exporter (`TensorLean.Check.Exporter`)

Emits complete, standalone, zero-`sorryAx`, zero-`native_decide` TensorLean proof packages
matching the official layout in `proofs/`:
- `DataRaceFree.lean` — `Reconstruct.DlfDrf.CertCore` DRF certificate (`drf_holds`)
- `Termination.lean`  — `Reconstruct.DlfDrf.CertCore` DLF & loop-ranking certificate (`dlf_holds`)
- `Concrete.lean`     — `Reconstruct.FootprintCert` single-`rfl` operational footprint (`fpExec_verified`)
- `Functional.lean`   — Loop invariants / binary search / Push-Pull injectivity (`functional_holds`)
- `Tolerance.lean`    — `Reconstruct.Numerics.Replay` dyadic `CheckTree` certificate (`write_fits`)
- `Goal.lean`         — Combined verification summary header
-/

namespace TensorLean.Check

open TensorLean.Cert

/-- Exported proof package files (`relativePath × contents`). -/
structure ExportedPackage where
  modulePrefix : String
  files        : List (String × String)

private def sanitizeModuleName (s : String) : String :=
  let cleaned := s.map fun c => if c.isAlphanum || c == '_' then c else '_'
  let trimmed := if cleaned.length > 48 then (cleaned.take 48).toString else cleaned
  if trimmed.isEmpty then "Kernel" else trimmed

/-- Render a complete 6-file standalone Lean 4 proof package from `ptxSrc` and `PipelineReport`. -/
def renderProofPackage (ptxSrc : String) (r : PipelineReport) (nsPrefix : String := "Generated") :
    ExportedPackage :=
  let modName := sanitizeModuleName r.kernelName
  let fullNs := s!"{nsPrefix}.{modName}"
  let drfLean := emitDrfCertificate r fullNs
  let dlfLean := emitDlfCertificate r fullNs
  let concreteLean := emitConcreteCertificate ptxSrc r.stmt r fullNs
  let functionalLean :=
    match r.specInfo.bind (fun sp => (detectGenericVal r.stmt sp).map (sp, ·)) with
    | some (sp, plan) => emitGenericFunctionalCertificate ptxSrc r.kernelName fullNs sp plan
    | none => emitFunctionalCertificate r r.traces fullNs ptxSrc
  let toleranceLean := emitToleranceCertificate r fullNs
  let structuralLean := emitStructuralCertificate r fullNs
  let specBindingOpt := r.specInfo.map fun sp => emitSpecBindingCertificate r sp fullNs
  let bugDisproofOpt := emitBugDisproofCertificate r fullNs
  let hasGenericVal := (r.specInfo.bind fun sp => detectGenericVal r.stmt sp).isSome
  let joinedWrites := r.rewritePlans.filter (fun (_, _, _, p) => p.joined)
  let hasSgrid :=
    (match r.specInfo with | some sp => supportsFullSgridFrame r.stmt sp | none => false) ||
    (concreteLean.splitOn "theorem sgrid_frame_and_footprint").length > 1
  let hasMemSpecFrame := (concreteLean.splitOn "theorem sgrid_memSpec_frame").length > 1
  let concreteCheck :=
    if hasSgrid then s!"#check @{fullNs}.Concrete.sgrid_frame_and_footprint"
    else s!"#check @{fullNs}.Concrete.fpExec_verified"
  let hasPipeDrf2D := (drfLean.splitOn "theorem shared_drf_2d").length > 1
  let hasLayer1Tc := (functionalLean.splitOn "namespace Write0_Site0").length > 1
  let functionalChecks : List String :=
    if hasGenericVal then
      [s!"#check @{fullNs}.Functional.functional_holds"]
    else if !joinedWrites.isEmpty then
      (joinedWrites.zipIdx.take 8).map fun ((site, outFld, _, _), idx) =>
        s!"#check @{fullNs}.Functional.Write{idx}_Site{site}_{outFld}.milestone_kl_eq_rawS"
    else if hasLayer1Tc then
      [s!"#check @{fullNs}.Functional.Write0_Site0.milestone_kl_eq_rawS",
       s!"#check @{fullNs}.Functional.functional_holds"]
    else if (functionalLean.splitOn "theorem functional_holds").length > 1 then
      [s!"#check @{fullNs}.Functional.functional_holds"]
    else []
  let (goalImports, goalSpecLines, goalDefs) := match r.specInfo with
    | some sp =>
      ([ "import DataRaceFree",
         "import Termination",
         "import Concrete",
         "import Structural",
         "import Functional",
         "import Tolerance",
         s!"import {sp.loweredModule}",
         "import ProofCore" ],
       [s!"  6. SpecBinding.lean   (`SpecBinding.spec_block_matches_analysis` + `StructuralSummary` bound to `{sp.loweredModule}`)",
        if hasSgrid then
          s!"  * Concrete.lean       (`Concrete.sgrid_frame_and_footprint` footprint and frame for official `{sp.specShortName}`)"
        else
          s!"  * Concrete.lean       (`Concrete.spec_block_eq` + `fpExec_verified` bound to official `{sp.specShortName}`)"],
       [s!"def officialSpecModule : String := {reprStr sp.loweredModule}",
        s!"def officialSpecName : String := {reprStr sp.specShortName}",
        s!"def hasFullSgridFrame : Bool := {hasSgrid}",
        s!"theorem official_memSpec_block_ok : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block = ⟨{sp.blockShape.x}, {sp.blockShape.y}, {sp.blockShape.z}⟩ := rfl"])
    | none =>
      ([ "import DataRaceFree",
         "import Termination",
         "import Concrete",
         "import Structural",
         "import Functional",
         "import Tolerance",
         "import ProofCore" ], [], [])
  let hasTmaStruct := (structuralLean.splitOn "theorem tma_2d_box_eval_sound").length > 1
  let hasEvalMod64 := (structuralLean.splitOn "theorem tma_2d_u64_evalMod_sound").length > 1
  let hasGridBij := (structuralLean.splitOn "theorem persistent_grid_element_bijection").length > 1
  let hasViewForms := (structuralLean.splitOn "theorem view_forms :").length > 1
  let hasViewFormsTol := (structuralLean.splitOn "theorem view_forms_tol :").length > 1
  let hasOutputPlaces := (structuralLean.splitOn "theorem output_places").length > 1
  let hasLaunchFits := (structuralLean.splitOn "theorem launch_fits_of_cuda").length > 1
  let hasCutsHold := (structuralLean.splitOn "theorem cuts_hold").length > 1
  let hasBoxOneWriter := (structuralLean.splitOn "theorem box_one_writer_of_no_padding").length > 1
  let hasBoxOutPlaces := (structuralLean.splitOn "theorem box_output_places_of_no_padding").length > 1
  let hasNestedAllStruct := (structuralLean.splitOn "theorem nested_box_all_structural_of_lands").length > 1
  let hasExactCoupled := (toleranceLean.splitOn "theorem exact_and_error_coupled").length > 1
  let hasHwInnerProd := (toleranceLean.splitOn "theorem write_hw_inner_prod_fits_tol").length > 1
  let goalChecks : List String := [
    s!"#check @{fullNs}.DRF.drf_holds"
  ] ++ (if hasPipeDrf2D then [s!"#check @{fullNs}.DRF.shared_drf_2d"] else []) ++ [
    s!"#check @{fullNs}.DLF.dlf_holds",
    concreteCheck
  ] ++ (if hasMemSpecFrame then [s!"#check @{fullNs}.Concrete.sgrid_memSpec_frame"] else []) ++ [
    s!"#check @{fullNs}.Structural.structural_holds"
  ] ++ (if hasViewForms then [s!"#check @{fullNs}.Structural.view_forms"] else [])
    ++ (if hasViewFormsTol then [s!"#check @{fullNs}.Structural.view_forms_tol"] else [])
    ++ (if hasOutputPlaces then [s!"#check @{fullNs}.Structural.output_places"] else [])
    ++ (if hasLaunchFits then [s!"#check @{fullNs}.Structural.launch_fits_of_cuda"] else [])
    ++ (if hasCutsHold then [s!"#check @{fullNs}.Structural.cuts_hold"] else [])
    ++ (if hasBoxOneWriter then [s!"#check @{fullNs}.Structural.box_one_writer_of_no_padding"] else [])
    ++ (if hasBoxOutPlaces then [s!"#check @{fullNs}.Structural.box_output_places_of_no_padding"] else [])
    ++ (if hasNestedAllStruct then [s!"#check @{fullNs}.Structural.nested_box_all_structural_of_lands"] else [])
    ++ (if hasTmaStruct then
    [s!"#check @{fullNs}.Structural.tma_wgmma_swizzle_cancel",
     s!"#check @{fullNs}.Structural.tma_2d_box_eval_sound",
     s!"#check @{fullNs}.Structural.wgAccumAt_bijection"]
    else []) ++ (if hasEvalMod64 then [s!"#check @{fullNs}.Structural.tma_2d_u64_evalMod_sound"] else [])
    ++ (if hasGridBij then
    [s!"#check @{fullNs}.Structural.persistent_grid_element_bijection",
     s!"#check @{fullNs}.Structural.all_grid_structural"]
    else []) ++ functionalChecks ++ [
    s!"#check @{fullNs}.Numerics.write_fits"
  ] ++ (if hasExactCoupled then [s!"#check @{fullNs}.Numerics.exact_and_error_coupled"] else [])
    ++ (if hasHwInnerProd then [s!"#check @{fullNs}.Numerics.write_hw_inner_prod_fits_tol"] else [])
  -- Pin the helper contract to the independently parsed Concrete.body.
  -- A #check alone would still succeed if functional_holds changed type.
  let postChecks := match r.specInfo with
    | some sp =>
      if sp.specShortName == "CuBlocksToBatchKernel_spec" then
        ["theorem batch_index_post :",
         s!"    TensorLean.Spec.Fa4BatchIndex.TotalCorrectOfMemSpec (𝕜 := ℝ) ({sp.entryNamespace}.memSpec (𝕜 := ℝ))",
         s!"      {fullNs}.Concrete.body := {fullNs}.Functional.functional_holds",
         "#print axioms batch_index_post"]
      else []
    | none => []
  -- The witness contains PTX sites, register bindings and two independent
  -- column orders per row. Lean recomputes it on the parsed concrete body.
  let (loopImports, loopChecks) := if r.onlineLoops.isEmpty then ([], []) else
    (["import TensorLean.Loop.OnlineExtract"],
     ["", "open TensorLean.Loop.OnlineRow",
      "def inferredLoops : List TensorLean.Loop.OnlineRow.Witness :=",
      reprStr r.onlineLoops,
      "set_option maxRecDepth 400000 in",
      "set_option maxHeartbeats 16000000 in",
      s!"theorem loop_extraction : extract {fullNs}.Concrete.body = .ok inferredLoops := by rfl",
      "set_option maxRecDepth 400000 in",
      "set_option maxHeartbeats 4000000 in",
      "-- For every recovered row, both outputs agree with the exact tensor reductions.",
      s!"theorem online_projection_correct : Solved {fullNs}.Concrete.body inferredLoops :=",
      "  solve loop_extraction (by rfl)",
      "#print axioms loop_extraction",
      "#print axioms online_projection_correct"])
  let (rowImports, rowChecks) := match r.attentionBindings with
    | none => ([], [])
    | some b =>
      (["import TensorLean.Check.AttentionOutput", "import TensorLean.Spec.AttentionRow"],
       ["", "-- Register flow at the output sites of this parsed PTX body.",
        "set_option maxRecDepth 400000 in",
        "set_option maxHeartbeats 5000000 in",
        "theorem sm90_output_dataflow :",
        s!"    TensorLean.Check.AttentionOutput.check ⟨{b.lse}, {b.output}, {b.scale}⟩ {fullNs}.Concrete.body inferredLoops = .ok () := by rfl",
        "#print axioms sm90_output_dataflow",
        "-- Independent exact-real row identities, assuming the shifted weights.",
        "#check @TensorLean.Spec.AttentionRow.lse_eq",
        "#check @TensorLean.Spec.AttentionRow.output_eq",
        "#check @TensorLean.Spec.AttentionRow.epilogue_eq",
        "#print axioms TensorLean.Spec.AttentionRow.epilogue_eq",
        "#print axioms TensorLean.Spec.AttentionRow.lse_eq",
        "#print axioms TensorLean.Spec.AttentionRow.output_eq"])
  let (lseImports, lseChecks) := match r.specInfo, r.attentionBindings,
      AttentionOutput.firstLsePlan r.attentionLseStores r.onlineLoops with
    | some sp, some b, some (store, plan) =>
      if !TensorLean.Spec.usesBatchAttentionMath sp then ([], []) else
      (["import TensorLean.Spec.AttentionBatchLse"],
       ["", "-- Checked binding from the first LSE store to its one-tile row projection.",
        s!"def firstLseStore : TensorLean.Check.AttentionOutput.LseStore := {reprStr store}",
        "def firstLsePlan : TensorLean.Loop.OnlineRow.Plan :=",
        "  " ++ (reprStr plan).replace "\n" " ",
        "set_option maxRecDepth 400000 in",
        "set_option maxHeartbeats 8000000 in",
        "theorem first_lse_plan_extracted :",
        s!"    (TensorLean.Check.AttentionOutput.checkStores ⟨{b.lse}, {b.output}, {b.scale}⟩ {fullNs}.Concrete.body inferredLoops).toOption.bind",
        "      (fun stores => TensorLean.Check.AttentionOutput.firstLsePlan stores inferredLoops) =",
        "          some (firstLseStore, firstLsePlan) := by rfl",
        "noncomputable def loweredLseMath : TensorLean.Spec.AttentionBatchLse.LseMath :=",
        "  fun B Hk G D Dv NQB NKB nq nk x b h i =>",
        s!"    ((({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec",
        "         { B := B, Hk := Hk, G := G, D := D, Dv := Dv, NQB := NQB, NKB := NKB,",
        "           seqlen_q := nq, seqlen_k := nk }).f_math () x).mLSE b 0 h i",
        "theorem lowered_lse_math_eq : loweredLseMath = TensorLean.Spec.AttentionBatchLse.batchForwardLse := rfl",
        "-- Exact-real projection of the selected Lowered specification.",
        "theorem first_lse_projection_eq_batchForward :",
        "    TensorLean.Spec.AttentionBatchLse.OneTileLseFor loweredLseMath firstLsePlan := by",
        "  rw [lowered_lse_math_eq]",
        "  exact TensorLean.Spec.AttentionBatchLse.one_tile_lse firstLsePlan (by decide)",
        "#print axioms first_lse_plan_extracted",
        "#print axioms first_lse_projection_eq_batchForward"])
    | _, _, _ => ([], [])
  let wgBoxChecks := if r.initialWgBoxes.isEmpty then [] else
    ["", "-- Concrete WGMMA/TMA address matches. Buffer visibility is a separate obligation.",
     "def initialWgBoxes : List TensorLean.Lift.WgBoxUse :=",
     reprStr r.initialWgBoxes,
     "set_option maxRecDepth 400000 in",
     "set_option maxHeartbeats 16000000 in",
     "theorem initial_wgmma_box_geometry :",
     "    initialWgBoxes.all (fun w => TensorLean.Spec.WgmmaTmaSource.covers w.operand w.box) = true := by rfl",
     "#print axioms initial_wgmma_box_geometry",
     "set_option maxRecDepth 400000 in",
     "set_option maxHeartbeats 6000000 in",
     "theorem initial_wgmma_source_sites :",
     s!"    TensorLean.Lift.checkWgBoxSites {fullNs}.Concrete.body initialWgBoxes = true := by rfl",
     "#print axioms initial_wgmma_source_sites",
     "-- Conditional on the producer completion and preservation to the operand read.",
     "theorem initial_wgmma_source_after_completion (w : TensorLean.Lift.WgBoxUse)",
     "    (hw : w ∈ initialWgBoxes) :",
     "    TensorLean.Spec.WgmmaTmaSource.CompletedBf16Source (K := ℝ) w.operand w.box :=",
     "  TensorLean.Spec.WgmmaTmaSource.bf16_operand_from_completion",
     "    (List.all_eq_true.mp initial_wgmma_box_geometry w hw)",
     "#print axioms initial_wgmma_source_after_completion",
     "theorem initial_wgmma_operand_eq_copied (w : TensorLean.Lift.WgBoxUse)",
     "    (hw : w ∈ initialWgBoxes) :",
     "    TensorLean.Spec.WgmmaTmaSource.Bf16CopyReplay (K := ℝ) w.operand w.box :=",
     "  TensorLean.Spec.WgmmaTmaSource.bf16_operand_eq_readCopied",
     "    (List.all_eq_true.mp initial_wgmma_box_geometry w hw)",
     "#print axioms initial_wgmma_operand_eq_copied"]
  let budgetChecks := if r.initialTmaBudgets.isEmpty then [] else
    ["", "-- Byte budgets of candidate initial phases, before the execution proof.",
     "def initialTmaBudgets : List TensorLean.Lift.TmaPhaseBudget :=",
     reprStr r.initialTmaBudgets,
     "theorem initial_tma_byte_budgets :",
     "    initialTmaBudgets.all TensorLean.Lift.TmaPhaseBudget.check = true := by decide",
     "#print axioms initial_tma_byte_budgets",
     "theorem initial_tma_budget_releases_on_trace (b : TensorLean.Lift.TmaPhaseBudget)",
     "    (hb : b ∈ initialTmaBudgets) {before after : PtxSem.Semantics.CTAShared ℝ} {mb : PtxSem.Semantics.MBar}",
     "    (start : before.mbar b.barrier = some mb) (arrived : mb.pending = 0)",
     "    (expected : mb.tx = (b.expectedBytes : Int)) (earlier : List Nat) (last : Nat)",
     "    (order : (earlier ++ [last]).Perm (b.copies.map Prod.snd))",
     "    (trace : TensorLean.Spec.WgmmaTmaSource.TmaCompletions b.barrier (earlier ++ [last]) before after) :",
     "    (after.mbar b.barrier).map (·.parityComplete mb.phase) = some true :=",
     "  b.releasesOnTrace (List.all_eq_true.mp initial_tma_byte_budgets b hb)",
     "    start arrived expected earlier last order trace",
     "#print axioms initial_tma_budget_releases_on_trace",
     "open PtxSem.Semantics TensorLean.Spec.TmaPhaseTrace in",
     "theorem initial_tma_wait_on_cta_trace (b : TensorLean.Lift.TmaPhaseBudget)",
     "    (hb : b ∈ initialTmaBudgets) {n : Nat} {L : Launch ℝ}",
     "    {before waiting : SCTAConfig ℝ n} {mb : MBar} {done todo : List Transfer}",
     "    (steps : PhaseSteps L b.barrier done before waiting)",
     "    (start : before.sh.mbar b.barrier = some mb) (arrived : mb.pending = 0)",
     "    (expected : mb.tx = (b.expectedBytes : Int)) (plan : List (Nat × Transfer))",
     "    (sizes : plan.map (fun (site, copy) => (site, copy.bytes)) = b.copies)",
     "    (order : (done ++ todo).Perm (plan.map Prod.snd))",
     "    {tid : Fin n} {dest : Reg .pred} {addr : Address B32}",
     "    {parity : PtxSem.Semantics.Operand B32} {raw : Addr} {q : Int}",
     "    (address : (waiting.threads tid).th.addr? addr = some raw)",
     "    (cell : L.sharedCell tid.val false raw = some b.barrier)",
     "    (par : ((waiting.threads tid).th.eval parity).bits? .w32 = some q)",
     "    (phase : q.toNat % 2 = mb.phase % 2) :",
     "    exec L tid.val (.mbarTryWaitParity dest addr parity) (waiting.threads tid).th waiting.sh =",
     "      .next ((waiting.threads tid).th.set dest (decide (todo = []))).next waiting.sh :=",
     "  b.waitOnCtaTrace (List.all_eq_true.mp initial_tma_byte_budgets b hb)",
     "    steps start arrived expected plan sizes order address cell par phase",
     "#print axioms initial_tma_wait_on_cta_trace"]
  let handoffChecks := if r.initialWgWaits.isEmpty then [] else
    ["", "def initialWgWaits : List TensorLean.Lift.WgSpinHandoff :=",
     reprStr r.initialWgWaits,
     "set_option maxRecDepth 400000 in",
     "set_option maxHeartbeats 16000000 in",
     "theorem initial_wgmma_wait_control :",
     s!"    initialWgWaits.all (fun h => h.checkControl {fullNs}.Concrete.body) = true := by rfl",
     "#print axioms initial_wgmma_wait_control"]
  let siblingChecks := if r.initialTmaSiblingCopies.isEmpty then [] else
    ["", "def initialTmaSiblingCopies : List TensorLean.Lift.TmaSiblingCopy :=",
     reprStr r.initialTmaSiblingCopies,
     "theorem initial_tma_sibling_disjoint :",
     "    initialTmaSiblingCopies.all TensorLean.Lift.TmaSiblingCopy.check = true := by decide",
     "#print axioms initial_tma_sibling_disjoint"]
  let wgBoxImports := if wgBoxChecks.isEmpty then [] else ["import TensorLean.Lift.WgmmaSource"]
  let goalLean := String.intercalate "\n" (goalImports ++ loopImports ++ rowImports ++ lseImports ++ wgBoxImports ++ [
    "",
    s!"/-! Auto-generated TensorLean proof package summary for `{r.kernelName}`.",
    s!"{r.formatSummary}",
    "",
    "Kernel-checked certificate theorems linked in this Goal.lean (official `proofs/` format):",
    "  1. DataRaceFree.lean  (`DRF.drf_holds`)",
    "  2. Termination.lean   (`DLF.dlf_holds` / `DLF.dlf_all_ctas`)",
    "  3. Concrete.lean      (`Concrete.sgrid_frame_and_footprint` / `Concrete.fpExec_verified`)",
    "  4. Functional.lean    (`Write*_Site*.milestone_kl_eq_rawS` / `Functional.functional_holds`)",
    "  5. Tolerance.lean     (`Numerics.write_fits` via `CheckTree` + `by decide`)"
  ] ++ goalSpecLines ++ [
    "-/",
    "",
    s!"namespace {fullNs}.Goal",
    s!"def kernelName : String := {reprStr r.kernelName}",
    s!"def threadGroupCount : Nat := {r.numGroups}",
    s!"def eventCount : Nat := {r.numEvents}",
    s!"def dlfStaticClean : Bool := {r.dlfReport.isClean}",
    s!"def drfDefiniteRaceCount : Nat := {r.drfReport.definiteRaces.length}",
    s!"def detectedBugCount : Nat := {r.detectedBugs.length}",
    s!"def certifiedWriteCount : Nat := {joinedWrites.length}",
    s!"def totalWriteCount : Nat := {r.rewritePlans.length}"
  ] ++ goalDefs ++ postChecks ++ loopChecks ++ rowChecks ++ lseChecks ++ wgBoxChecks ++ budgetChecks ++ handoffChecks ++ siblingChecks ++ [
    s!"end {fullNs}.Goal",
    ""
  ] ++ goalChecks ++ [
    ""
  ])
  let userSpecFiles := match r.specInfo.bind (·.externalSpecSource) with
    | some src => [("UserSpec.lean", src)]
    | none => []
  let baseFiles := userSpecFiles ++ [
      ("DataRaceFree.lean", drfLean),
      ("Termination.lean", dlfLean),
      ("Concrete.lean", concreteLean),
      ("Structural.lean", structuralLean),
      ("Functional.lean", functionalLean),
      ("Tolerance.lean", toleranceLean),
      ("Goal.lean", goalLean)
    ]
  let withSpec := match specBindingOpt with
    | some sb => baseFiles ++ [("SpecBinding.lean", sb)]
    | none => baseFiles
  let allFiles := match bugDisproofOpt with
    | some dp => withSpec ++ [("BugDisproof.lean", dp)]
    | none => withSpec
  { modulePrefix := fullNs
    files := allFiles }

/-- Write an `ExportedPackage` to disk under `outDir`. -/
def writeProofPackage (outDir : System.FilePath) (pkg : ExportedPackage) : IO Unit := do
  IO.FS.createDirAll outDir
  for (relPath, contents) in pkg.files do
    let dst := outDir / relPath
    if let some parent := dst.parent then
      IO.FS.createDirAll parent
    IO.FS.writeFile dst contents

end TensorLean.Check
