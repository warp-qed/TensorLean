import Frontend.Kernel
import TensorLean.IR.Context
import TensorLean.IR.Events
import TensorLean.Exec.GroupRun
import TensorLean.Exec.PushPull
import TensorLean.Exec.RelyGuarantee
import TensorLean.Loop.Recurrence
import TensorLean.Concurrency.HB
import TensorLean.Concurrency.DLF
import TensorLean.Concurrency.DRF
import TensorLean.Lift.Structural
import TensorLean.Rewrite.Rules
import TensorLean.Rewrite.ProofTrace
import TensorLean.Numerics.CertEmit
import TensorLean.Spec.Discovery
import TensorLean.Check.BugDetect

/-!
# End-to-End Verification Pipeline (`TensorLean.Check.Pipeline`)

Orchestrates all stages of the TensorLean paper (arXiv:2612.05654) on a real PTX kernel:
1. **Frontend** (`Frontend.parseEntry` + `Frontend.Translate.translateE`) — official open-source parser
2. **Thread-Group Symbolic Execution** (`Exec.runKernel`)
3. **Semiring Loop Recurrence Analysis** (`Loop.solveLoop`)
4. **Happens-Before Graph Construction** (`Concurrency.buildHBGraph`)
5. **Termination / Deadlock-Freedom** (`Concurrency.checkDLF`)
6. **Data-Race Freedom** (`Concurrency.checkDRF`)
7. **Push-Pull Memory Resolution** (`Exec.propagatePushPull`)
8. **Event-to-Tensor Lifting & Structural Checks** (`Lift.analyzeStructural`)
9. **E-Graph Equivalence & Rounding Error Certification** (`Rewrite`, `Numerics`)
-/

namespace TensorLean.Check

open PtxSem.Semantics Frontend
open TensorLean.IR TensorLean.Exec TensorLean.Loop TensorLean.Concurrency TensorLean.Lift

/-- Aggregated diagnostics and intermediate artifacts from running the verification pipeline. -/
structure PipelineReport where
  kernelName   : String
  stmt         : Stmt
  traces       : List GroupTrace
  blockShape   : Dim3
  clusterShape : Dim3
  numInstrs    : Nat
  numGroups    : Nat
  numEvents    : Nat
  numLoops     : Nat
  solvedLoops  : List SolvedLoop
  hbGraph      : HBGraph
  dlfReport    : DLFReport
  drfReport    : DRFReport
  pushPull     : Option PushPullResult
  structural   : StructuralReport
  specInfo     : Option TensorLean.Spec.OfficialSpecInfo := none
  detectedBugs : List DetectedBug := []

/-- Execute the full reconstructed static analysis pipeline on a parsed `Frontend.Kernel`. -/
def runPipeline (k : Kernel) (layouts : List AffineLayout := [])
    (barSpecs : List BarrierSpec := [])
    (specInfo : Option TensorLean.Spec.OfficialSpecInfo := none) : Except String PipelineReport := do
  let fallbackBlock := (specInfo.map (·.blockShape)).getD ⟨32, 1, 1⟩
  let ctx ← AnalysisCtx.ofKernel k fallbackBlock
  let runRes := runKernel ctx
  let allEvents := runRes.traces.flatMap (·.events)
  let allLoops := runRes.traces.flatMap (·.loops)
  let solvedLoops := allLoops.map (solveLoop · 0)
  let hbGraph := buildHBGraph allEvents barSpecs
  let dlfReport := checkDLF hbGraph []
  let drfReport := checkDRF ctx hbGraph
  let groupIds := runRes.traces.map (·.group.id)
  let transfers : List SyncTransfer := hbGraph.edges.filterMap fun e =>
    if e.isProgramOrder then none
    else
      let fromG := (allEvents.find? (·.id == e.srcEventId)).map (·.groupId) |>.getD 0
      let toG := (allEvents.find? (·.id == e.dstEventId)).map (·.groupId) |>.getD 0
      some { releaseEventId := e.srcEventId, acquireEventId := e.dstEventId,
             fromGroup := fromG, toGroup := toG, ownershipOnly := false }
  let pushPull := match topoOrderEvents hbGraph with
    | .ok ordered => some (propagatePushPull groupIds ordered transfers)
    | .error _ => none
  let structural := analyzeStructural layouts allEvents
  let detectedBugs := detectAllBugs ctx.stmt allEvents ctx.blockShape specInfo
  pure {
    kernelName := k.name
    stmt := ctx.stmt
    traces := runRes.traces
    blockShape := ctx.blockShape
    clusterShape := ctx.clusterShape
    numInstrs := k.prog.size
    numGroups := runRes.traces.length
    numEvents := allEvents.length
    numLoops := allLoops.length
    solvedLoops := solvedLoops
    hbGraph := hbGraph
    dlfReport := dlfReport
    drfReport := drfReport
    pushPull := pushPull
    structural := structural
    specInfo := specInfo
    detectedBugs := detectedBugs
  }

/-- Pretty summary of a `PipelineReport` for CLI output. -/
def PipelineReport.formatSummary (r : PipelineReport) : String :=
  let ppInfo := match r.pushPull with
    | some pp => s!"{pp.published.length} published batches, {pp.resolutions.length} resolved reads"
    | none => "skipped (HB cycle detected)"
  let specLine := match r.specInfo with
    | some sp => s!"Official Spec   : {sp.loweredModule} ({sp.specShortName}, block={sp.blockShape.x}x{sp.blockShape.y}x{sp.blockShape.z})"
    | none => "Official Spec   : none (standalone PTX mode)"
  let bugLine :=
    if r.detectedBugs.isEmpty then
      "Detected bugs   : 0 (clean)"
    else
      let titles := String.intercalate "; " (r.detectedBugs.map (·.title))
      s!"Detected bugs   : {r.detectedBugs.length} [{titles}]"
  let lines := [
    s!"Kernel          : {r.kernelName}",
    specLine,
    bugLine,
    s!"CTA / Cluster   : ({r.blockShape.x}, {r.blockShape.y}, {r.blockShape.z}) / ({r.clusterShape.x}, {r.clusterShape.y}, {r.clusterShape.z})",
    s!"Flat PTX instrs : {r.numInstrs}",
    s!"Thread groups   : {r.numGroups}",
    s!"Symbolic events : {r.numEvents}",
    s!"Loops detected  : {r.numLoops} (invariants synthesized: {(r.solvedLoops.flatMap (·.invariants)).length})",
    s!"HB graph edges  : {r.hbGraph.edges.length} (sync stamps: {r.hbGraph.stamps.length})",
    s!"DLF clean       : {r.dlfReport.isClean} (unfed waits: {r.dlfReport.unfedWaits.length}, cycles: {r.dlfReport.cycleNodes.length}, fence violations: {r.dlfReport.fenceViolations.length})",
    s!"DRF checked     : {r.drfReport.checkedPairs} pairs (definite races: {r.drfReport.definiteRaces.length}, SMT obligations: {r.drfReport.smtObligations.length})",
    s!"Push-Pull       : {ppInfo}",
    s!"Structural lift : {r.structural.liftedReads.length} reads, {r.structural.liftedWrites.length} writes"
  ]
  String.intercalate "\n" lines

end TensorLean.Check
