import TensorLean.Check.Pipeline
import TensorLean.Cert.DrfEmit
import TensorLean.Cert.DlfEmit
import TensorLean.Cert.FootprintEmit
import TensorLean.Cert.NumericsEmit
import TensorLean.Cert.FunctionalEmit
import TensorLean.Cert.GenericValEmit
import TensorLean.Cert.SpecBindEmit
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
  let specBindingOpt := r.specInfo.map fun sp => emitSpecBindingCertificate r sp fullNs
  let bugDisproofOpt := emitBugDisproofCertificate r fullNs
  let (goalImports, goalSpecLines, goalDefs) := match r.specInfo with
    | some sp =>
      let hasSgrid := supportsFullSgridFrame r.stmt sp
      ([s!"import {sp.loweredModule}", "import ProofCore"],
       [s!"  6. SpecBinding.lean   (`SpecBinding.spec_block_matches_analysis` + `StructuralSummary` bound to `{sp.loweredModule}`)",
        if hasSgrid then
          s!"  * Concrete.lean       (`Concrete.sgrid_frame_and_footprint` bound end-to-end to official `{sp.specShortName}`)"
        else
          s!"  * Concrete.lean       (`Concrete.spec_block_eq` + `fpExec_verified` bound to official `{sp.specShortName}`)"],
       [s!"def officialSpecModule : String := {reprStr sp.loweredModule}",
        s!"def officialSpecName : String := {reprStr sp.specShortName}",
        s!"def hasFullSgridFrame : Bool := {hasSgrid}",
        s!"theorem official_memSpec_block_ok : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block = ⟨{sp.blockShape.x}, {sp.blockShape.y}, {sp.blockShape.z}⟩ := rfl"])
    | none =>
      (["import ProofCore"], [], [])
  let goalLean := String.intercalate "\n" (goalImports ++ [
    "",
    s!"/-! Auto-generated TensorLean proof package summary for `{r.kernelName}`.",
    s!"{r.formatSummary}",
    "",
    "Standalone kernel-checked certificate files in this package:",
    "  1. DataRaceFree.lean  (`DRF.drf_holds`)",
    "  2. Termination.lean   (`DLF.dlf_holds`)",
    "  3. Concrete.lean      (`Concrete.fpExec_verified` via `stmt_of%` + `by rfl`)",
    "  4. Functional.lean    (`Functional.functional_holds` + `Functional.rg_soundness`)",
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
    s!"def detectedBugCount : Nat := {r.detectedBugs.length}"
  ] ++ goalDefs ++ [
    s!"end {fullNs}.Goal",
    ""
  ])
  let userSpecFiles := match r.specInfo.bind (·.externalSpecSource) with
    | some src => [("UserSpec.lean", src)]
    | none => []
  let baseFiles := userSpecFiles ++ [
      ("DataRaceFree.lean", drfLean),
      ("Termination.lean", dlfLean),
      ("Concrete.lean", concreteLean),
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
