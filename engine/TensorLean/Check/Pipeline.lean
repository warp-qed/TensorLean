import Frontend.Kernel
import TensorLean.IR.Context
import TensorLean.IR.Events
import TensorLean.Exec.GroupRun
import TensorLean.Exec.LoopClose
import TensorLean.Exec.PushPull
import TensorLean.Exec.EpochPushPull
import TensorLean.Exec.ClosedExec
import TensorLean.Exec.TensorCoreClose
import TensorLean.Exec.RelyGuarantee
import TensorLean.Loop.Recurrence
import TensorLean.Concurrency.HB
import TensorLean.Concurrency.DLF
import TensorLean.Concurrency.DRF
import TensorLean.Concurrency.AsyncPipe
import TensorLean.Lift.Structural
import TensorLean.Rewrite.Rules
import TensorLean.Rewrite.ProofTrace
import TensorLean.Rewrite.CertSearch
import TensorLean.Numerics.CertEmit
import TensorLean.Numerics.SummarySynth
import TensorLean.Spec.Discovery
import TensorLean.Spec.SpecLower
import TensorLean.Spec.SpecExpr
import TensorLean.Cert.DlfDrfSynth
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

open PtxSem.Semantics PtxSem.Symbolic.Reconstruct.FootprintCert Frontend
open TensorLean.IR TensorLean.Exec TensorLean.Loop TensorLean.Concurrency TensorLean.Lift
open TensorLean.Spec TensorLean.Cert

/-- Aggregated diagnostics and intermediate artifacts from running the verification pipeline. -/
structure PipelineReport where
  kernelName    : String
  stmt          : Stmt
  traces        : List GroupTrace
  blockShape    : Dim3
  clusterShape  : Dim3
  numInstrs     : Nat
  numGroups     : Nat
  numEvents     : Nat
  numLoops      : Nat
  solvedLoops   : List SolvedLoop
  closedLoops   : List ClosedLoop := []
  fpHints       : List FpLoopHint := []
  hbGraph       : HBGraph
  dlfReport     : DLFReport
  dlfSynth      : Option SynthesizedDlf := none
  asyncPipe     : Option AsyncPipeReport := none
  drfReport     : DRFReport
  pushPull      : Option PushPullResult
  epochPushPull : Option EpochPushPullResult := none
  closedExec    : Option ClosedExecResult := none
  tensorCore    : Option TensorCoreSummary := none
  parsedSpecs   : List ParsedSpecOutput := []
  rewritePlans  : List (String × Bool × TensorLean.Rewrite.RewritePlan) := []
  numericsSynth : Option TensorLean.Numerics.NumericsSynthReport := none
  structural    : StructuralReport
  specInfo      : Option TensorLean.Spec.OfficialSpecInfo := none
  detectedBugs  : List DetectedBug := []

/-- Execute the full reconstructed static analysis pipeline on a parsed `Frontend.Kernel`. -/
def runPipeline (k : Kernel) (layouts : List AffineLayout := [])
    (barSpecs : List BarrierSpec := [])
    (specInfo : Option TensorLean.Spec.OfficialSpecInfo := none) : Except String PipelineReport := do
  let fallbackBlock := (specInfo.map (·.blockShape)).getD ⟨32, 1, 1⟩
  let ctx ← AnalysisCtx.ofKernel k fallbackBlock
  let runRes := runKernel ctx
  let allEvents := runRes.traces.flatMap (·.events)
  let allLoops := runRes.traces.flatMap (·.loops)
  let closedLoops := allLoops.map (closeLoopStub · 0)
  let solvedLoops := closedLoops.map (·.solved)
  let fpHints := closedLoops.filterMap fun cl =>
    if cl.fpHint.invModified.isEmpty then none else some cl.fpHint
  let hbGraph := buildHBGraph allEvents barSpecs
  let dlfReport := checkDLF hbGraph []
  let drfReport := checkDRF ctx hbGraph
  let paramSpecs : List (Nat × Width) := match specInfo with
    | some sp => (resolveSpecVarBindings sp).map fun b => (b.totalOffset, if b.isPointer then .w64 else b.width)
    | none => []
  let dlfSynth := synthesizeDlfSummary ctx.stmt ctx.blockShape paramSpecs closedLoops
  let asyncPipe := analyzeAsyncPipeline ctx.blockShape.size runRes.traces
  let tensorCore := summarizeTensorCoreLoops allEvents allLoops closedLoops
  let globalWritesForNum := allEvents.filterMap fun ev =>
    match ev.kind with
    | .memWrite .global _ bytes val _ _ => some (ev.site, bytes, val)
    | _ => none
  let numericsSynth := TensorLean.Numerics.synthesizeNumericsReport globalWritesForNum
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
  let epochPushPull := resolveBarrierEpochs allEvents
  let closedExec := runClosedKernel ctx specInfo
  let parsedSpecs : List ParsedSpecOutput :=
    match specInfo with
    | some sp =>
      match sp.specSource with
      | some spSrc =>
        let bindings := resolveSpecVarBindings sp
        let outIdx? := closedExec.writes.head?.bind (extractWriteElemIndex bindings)
        parseSpecFMath spSrc sp outIdx?
      | none => []
    | none => []
  let rewritePlans : List (String × Bool × TensorLean.Rewrite.RewritePlan) :=
    parsedSpecs.filterMap fun ps =>
      match closedExec.writes.head? with
      | some gw =>
        let plan := TensorLean.Rewrite.searchRewriteCert gw.liftedVal ps.specTerm
        some (ps.outField, ps.isReal, plan)
      | none => none
  let effLayouts :=
    if !layouts.isEmpty then layouts
    else (specInfo.map extractAffineLayouts).getD []
  let structural := analyzeStructural effLayouts allEvents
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
    closedLoops := closedLoops
    fpHints := fpHints
    hbGraph := hbGraph
    dlfReport := dlfReport
    dlfSynth := some dlfSynth
    asyncPipe := some asyncPipe
    drfReport := drfReport
    pushPull := pushPull
    epochPushPull := some epochPushPull
    closedExec := some closedExec
    tensorCore := some tensorCore
    parsedSpecs := parsedSpecs
    rewritePlans := rewritePlans
    numericsSynth := some numericsSynth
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
  let dlfKindLine := match r.dlfSynth with
    | some ds => s!"DLF ProofCore   : {reprStr ds.proofKind}"
    | none => "DLF ProofCore   : none"
  let epLine := match r.epochPushPull with
    | some ep => s!"Epoch Push-Pull : {ep.numEpochs} epochs, {ep.published.length} shared writes, {ep.resolvedReads.length} unified reads"
    | none => "Epoch Push-Pull : none"
  let rwJoined := r.rewritePlans.filter (fun (_, _, p) => p.joined)
  let rwLine :=
    let closedW := (r.closedExec.map (·.writes.length)).getD 0
    s!"Closed / Rewrite: {closedW} closed global writes, {r.parsedSpecs.length} parsed f_math outputs, {rwJoined.length}/{r.rewritePlans.length} RewriteCert joined"
  let apLine := match r.asyncPipe with
    | some ap => s!"Async Pipeline  : {ap.diagnostic} (tma={ap.hasTma}, wgmma={ap.hasWgmma}, tcgen05={ap.hasTcgen05})"
    | none => "Async Pipeline  : none"
  let tcLine := match r.tensorCore with
    | some tc => s!"TensorCore Close: {tc.mmaAccums.length} MMA accum loops, {tc.tcMmaTiles.length} tcgen05 tiles, {tc.softCocycles.length} online-softmax cocycles"
    | none => "TensorCore Close: none"
  let numLine := match r.numericsSynth with
    | some ns => s!"Numerics Honest : exact={ns.exactCount}, verifiedFP={ns.verifiedFpCount}, unverified={ns.unverifiedCount} (allCertified={ns.allCertified})"
    | none => "Numerics Honest : none"
  let lines := [
    s!"Kernel          : {r.kernelName}",
    specLine,
    bugLine,
    s!"CTA / Cluster   : ({r.blockShape.x}, {r.blockShape.y}, {r.blockShape.z}) / ({r.clusterShape.x}, {r.clusterShape.y}, {r.clusterShape.z})",
    s!"Flat PTX instrs : {r.numInstrs}",
    s!"Thread groups   : {r.numGroups}",
    s!"Symbolic events : {r.numEvents}",
    s!"Loops detected  : {r.numLoops} (invariants: {(r.solvedLoops.flatMap (·.invariants)).length}, tripCounts: {(r.closedLoops.filter (·.tripCount.isSome)).length}, fpHints: {r.fpHints.length})",
    s!"HB graph edges  : {r.hbGraph.edges.length} (sync stamps: {r.hbGraph.stamps.length})",
    s!"DLF clean       : {r.dlfReport.isClean} (unfed waits: {r.dlfReport.unfedWaits.length}, cycles: {r.dlfReport.cycleNodes.length}, fence violations: {r.dlfReport.fenceViolations.length})",
    dlfKindLine,
    apLine,
    s!"DRF checked     : {r.drfReport.checkedPairs} pairs (definite races: {r.drfReport.definiteRaces.length}, SMT obligations: {r.drfReport.smtObligations.length})",
    s!"Push-Pull       : {ppInfo}",
    epLine,
    rwLine,
    tcLine,
    numLine,
    s!"Structural lift : {r.structural.liftedReads.length} reads, {r.structural.liftedWrites.length} writes"
  ]
  String.intercalate "\n" lines

end TensorLean.Check
