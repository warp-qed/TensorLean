import Frontend.Kernel
import TensorLean.IR.Context
import TensorLean.IR.Events
import TensorLean.Exec.GroupRun
import TensorLean.Exec.LoopClose
import TensorLean.Exec.PushPull
import TensorLean.Exec.EpochPushPull
import TensorLean.Exec.ClosedExec
import TensorLean.Exec.UnifiedExec
import TensorLean.Exec.TensorCoreClose
import TensorLean.Exec.RelyGuarantee
import TensorLean.Loop.Recurrence
import TensorLean.Concurrency.HB
import TensorLean.Concurrency.DLF
import TensorLean.Concurrency.DRF
import TensorLean.Concurrency.AsyncPipe
import TensorLean.Lift.Structural
import TensorLean.Lift.TmaWgmmaLift
import TensorLean.Lift.WgmmaSource
import TensorLean.Lift.TileScheduler
import TensorLean.Rewrite.Rules
import TensorLean.Rewrite.ProofTrace
import TensorLean.Rewrite.CertSearch
import TensorLean.Numerics.CertEmit
import TensorLean.Numerics.SummarySynth
import TensorLean.Spec.Discovery
import TensorLean.Spec.MetaExtract
import TensorLean.Spec.SpecLower
import TensorLean.Spec.SpecExpr
import TensorLean.Spec.SourceAssertCut
import TensorLean.SMT.Solver
import TensorLean.Cert.DlfDrfSynth
import TensorLean.Check.BugDetect
import TensorLean.Check.AttentionOutput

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
  attentionBindings : Option AttentionOutput.Bindings := none
  attentionLseStores : List AttentionOutput.LseStore := []
  onlineLoops : List OnlineRow.Witness := []
  onlineFailure : Option String := none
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
  unifiedExec   : Option UnifiedExecSummary := none
  tensorCore    : Option TensorCoreSummary := none
  tmaWgmma      : Option TmaWgmmaLiftReport := none
  initialWgBoxes : List WgBoxUse := []
  initialTmaBudgets : List TmaPhaseBudget := []
  initialWgWaits : List WgSpinHandoff := []
  initialTmaSiblingCopies : List TmaSiblingCopy := []
  tileSched     : Option TileSchedulerSpec := none
  parsedSpecs   : List ParsedSpecOutput := []
  rewritePlans  : List (Nat × String × Bool × TensorLean.Rewrite.RewritePlan) := []
  numericsSynth : Option TensorLean.Numerics.NumericsSynthReport := none
  structural    : StructuralReport
  specInfo      : Option TensorLean.Spec.OfficialSpecInfo := none
  metaSpecLoaded : Bool := false
  specMeta      : TensorLean.Spec.ResolvedSpecMeta := .empty
  sourceAsserts : TensorLean.Spec.SourceAssertBundle := .empty
  detectedBugs  : List DetectedBug := []
  smtSummary    : Option TensorLean.SMT.SmtPipelineSummary := none

/-- Execute the full reconstructed static analysis pipeline on a parsed `Frontend.Kernel`. -/
def runPipeline (k : Kernel) (layouts : List AffineLayout := [])
    (barSpecs : List BarrierSpec := [])
    (specInfo : Option TensorLean.Spec.OfficialSpecInfo := none)
    (sourceAsserts : TensorLean.Spec.SourceAssertBundle := .empty) : Except String PipelineReport := do
  let fallbackBlock := (specInfo.map (·.blockShape)).getD ⟨32, 1, 1⟩
  let ctx ← AnalysisCtx.ofKernel k fallbackBlock
  let specMeta := (specInfo.map deriveSpecMeta).getD .empty
  -- Synthesize from structured instructions even for standalone PTX. Only
  -- the final address/scale checks require a compatible lowered binding.
  let (onlineLoops, onlineFailure) := match OnlineRow.extract ctx.stmt with
    | .ok ws => (ws, none)
    | .error msg => ([], some msg)
  let (attentionBindings, attentionLseStores) ← match specInfo with
    | some sp => do
      let forwardLayout := sp.bindingTable.any (·.1 == "mLSE") &&
        sp.bindingTable.any (·.1 == "softmax_scale_log2") &&
        sp.tensorMapBindings.any (·.1 == "mO")
      if !forwardLayout then pure (none, [])
      else
        let vars := resolveSpecVarBindings sp
        let some lse := vars.find? (·.srcVar == "mLSE") | throw "missing mLSE binding"
        let some scale := vars.find? (·.srcVar == "softmax_scale_log2") | throw "missing scale binding"
        let some out := specMeta.tmaLayouts.find? (fun t => t.isOutput && t.varName == "mO")
          | throw "missing mO tensor map"
        let b : AttentionOutput.Bindings := ⟨lse.totalOffset, out.tmapOffset, scale.totalOffset⟩
        if let some msg := onlineFailure then
          throw s!"unverified online recurrence: {msg}"
        if onlineLoops.isEmpty then throw "unverified online recurrence: missing delayed P×V loop"
        match AttentionOutput.checkStores b ctx.stmt onlineLoops with
        | .error msg => throw s!"unverified SM90 output dataflow: {msg}"
        | .ok stores => pure (some b, stores)
    | none => pure (none, [])
  let runRes := runKernel ctx
  let allEvents := runRes.traces.flatMap (·.events)
  let allLoops := runRes.traces.flatMap (·.loops)
  let closedLoops := allLoops.map (closeLoopStub · 0)
  let solvedLoops := closedLoops.map (·.solved)
  let fpHints := closedLoops.filterMap fun cl =>
    if cl.fpHint.invModified.isEmpty then none else some cl.fpHint
  let hbGraph := buildHBGraph allEvents barSpecs
  let loopRankings := solvedLoops.filterMap (·.ranking?)
  let dlfReport := checkDLF hbGraph loopRankings
  let drfReport := checkDRF ctx hbGraph
  let paramSpecs : List (Nat × Width) := match specInfo with
    | some sp => (resolveSpecVarBindings sp).map fun b => (b.totalOffset, if b.isPointer then .w64 else b.width)
    | none => []
  let dlfSynth0 := synthesizeDlfSummary ctx.stmt ctx.blockShape paramSpecs closedLoops
  let asyncPipe := analyzeAsyncPipeline ctx.blockShape.size runRes.traces
  let dlfSynth : SynthesizedDlf :=
    match dlfSynth0.proofKind with
    | .unsupported _ =>
      if asyncPipe.pipeBridgeChecked then
        { dlfSynth0 with
          summary := asyncPipe.synthesizedDlf.getD dlfSynth0.summary
          proofKind := .asyncPipeBridge asyncPipe.stages asyncPipe.hasTma asyncPipe.hasWgmma asyncPipe.hasTcgen05 }
      else dlfSynth0
    | _ => dlfSynth0
  let tensorCore := summarizeTensorCoreLoops allEvents allLoops closedLoops
  let tmaWgmma := analyzeTmaWgmmaLift allEvents specMeta
  let initialWgBoxes := synthesizeWgBoxUses tmaWgmma (onlineLoops.flatMap (·.firstSites)) ctx.stmt runRes.traces
  let initialTmaBudgets := synthesizeInitialTmaBudgets ctx.stmt tmaWgmma initialWgBoxes runRes.traces
  let initialWgWaits := synthesizeWgSpinHandoffs ctx.stmt initialWgBoxes initialTmaBudgets runRes.traces
  let initialTmaSiblingCopies := synthesizeTmaSiblingCopies tmaWgmma initialWgBoxes initialTmaBudgets
  let tileSched := analyzeTileScheduler specMeta (some tmaWgmma)
  let closedExec := runClosedKernel ctx specInfo
  let groupIds := runRes.traces.map (·.group.id)
  let rawTransfers : List SyncTransfer := hbGraph.edges.filterMap fun e =>
    if e.isProgramOrder then none
    else
      let fromG := (allEvents.find? (·.id == e.srcEventId)).map (·.groupId) |>.getD 0
      let toG := (allEvents.find? (·.id == e.dstEventId)).map (·.groupId) |>.getD 0
      some { releaseEventId := e.srcEventId, acquireEventId := e.dstEventId,
             fromGroup := fromG, toGroup := toG, ownershipOnly := false }
  let classifiedTransfers := classifyLoopTransfers allEvents rawTransfers
  let pushPull := match topoOrderEvents hbGraph with
    | .ok ordered => some (propagatePushPull groupIds ordered classifiedTransfers)
    | .error _ => none
  let epochPushPull := resolveBarrierEpochs allEvents
  let unifiedExec := buildUnifiedExec runRes.traces closedExec epochPushPull classifiedTransfers
  let rawGlobalWrites := allEvents.filterMap fun ev =>
    match ev.kind with
    | .memWrite .global _ bytes val _ _ => some (ev.site, bytes, val)
    | .tmaStore .. => some (ev.site, 16, .unknown)
    | _ => none
  -- Deduplicate global writes by site
  let dedupWrites (ws : List (Nat × Nat × PtxSem.Symbolic.SymTerm)) : List (Nat × Nat × PtxSem.Symbolic.SymTerm) := Id.run do
    let mut seen : Std.HashSet Nat := {}
    let mut acc : Array (Nat × Nat × PtxSem.Symbolic.SymTerm) := #[]
    for (site, bytes, val) in ws do
      if !seen.contains site && acc.size < 64 then
        seen := seen.insert site
        acc := acc.push (site, bytes, val)
    pure acc.toList
  let closedWritesForNum := dedupWrites (unifiedExec.writes.map fun w => (w.site, w.bytes, w.resolvedVal))
  let rawWritesForNum := dedupWrites rawGlobalWrites
  let numFromClosed := TensorLean.Numerics.synthesizeNumericsReport closedWritesForNum specMeta
  let numFromRaw := TensorLean.Numerics.synthesizeNumericsReport rawWritesForNum specMeta
  let numericsSynth :=
    let closedTot := numFromClosed.verifiedFpCount + numFromClosed.exactCount
    let rawTot := numFromRaw.verifiedFpCount + numFromRaw.exactCount
    if !closedWritesForNum.isEmpty &&
       (closedTot > rawTot ||
        (!specMeta.inputRanges.isEmpty && closedTot ≥ rawTot && numFromClosed.verifiedFpCount ≥ numFromRaw.verifiedFpCount) ||
        (numFromClosed.allCertified && (!specMeta.inputRanges.isEmpty || !numFromRaw.allCertified))) then
      numFromClosed
    else numFromRaw
  -- Match EVERY unified global write to its spec `f_math`/`f_machine` output via `specMeta.findOutByBase`!
  let (parsedSpecs, rewritePlans) : List ParsedSpecOutput × List (Nat × String × Bool × TensorLean.Rewrite.RewritePlan) :=
    match specInfo with
    | some sp =>
      match sp.specSource with
      | some spSrc =>
        let bindings := resolveSpecVarBindings sp
        let baseSpecs := parseSpecFMath spSrc sp none
        let plans := (closedExec.writes.zip unifiedExec.writes).filterMap fun (gw, uw) => do
          -- batchForward's opaque arithmetic fallback describes O. LSE must use
          -- the spec's mLSE projection and its own per-write proof.
          if gw.unresolvedCollective || attentionLseStores.any (·.site == gw.site) then failure
          let targetField? : Option String :=
            match gw.baseParamOff.bind specMeta.findOutByBase with
            | some ol => some ol.outField
            | none => baseSpecs.head?.map (·.outField)
          let outIdx? := extractWriteElemIndex bindings gw specMeta ctx.blockShape.size
          let outCoords := extractWriteCoords gw specMeta ctx.blockShape.size
          let specsForWrite : List ParsedSpecOutput := parseSpecFMath spSrc sp outIdx? outCoords
          let psOpt : Option ParsedSpecOutput := match targetField? with
            | some tf => specsForWrite.find? (fun (p : ParsedSpecOutput) => p.outField == tf) <|> specsForWrite.head?
            | none => specsForWrite.head?
          psOpt.map fun (ps : ParsedSpecOutput) =>
            let plan := TensorLean.Rewrite.searchRewriteCert uw.resolvedVal ps.specTerm [] {} specMeta
            (gw.site, ps.outField, ps.isReal, plan)
        (baseSpecs, plans)
      | none => ([], [])
    | none => ([], [])
  let effLayouts :=
    if !layouts.isEmpty then layouts
    else (specInfo.map extractAffineLayouts).getD []
  let structural := analyzeStructural effLayouts allEvents
  let detectedBugs := detectAllBugs ctx.stmt allEvents ctx.blockShape specInfo drfReport.definiteRaces dlfReport.isClean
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
    unifiedExec := some unifiedExec
    tensorCore := some tensorCore
    tmaWgmma := some tmaWgmma
    initialWgBoxes := initialWgBoxes
    initialTmaBudgets := initialTmaBudgets
    initialWgWaits := initialWgWaits
    initialTmaSiblingCopies := initialTmaSiblingCopies
    tileSched := tileSched
    parsedSpecs := parsedSpecs
    rewritePlans := rewritePlans
    numericsSynth := some numericsSynth
    structural := structural
    specInfo := specInfo
    specMeta := specMeta
    attentionBindings := attentionBindings
    attentionLseStores := attentionLseStores
    onlineLoops := onlineLoops
    onlineFailure := onlineFailure
    sourceAsserts := sourceAsserts
    detectedBugs := detectedBugs
  }

/-- Run online Z3 SMT checks over DRF alias obligations, DLF ranking obligations, and
    `QF_BV` bug-detection queries (capped by query budget for bounded wall-clock latency). -/
def runOnlineSmt (report : PipelineReport) (maxDrfQueries : Nat := 24)
    (maxBugQueries : Nat := 12) (timeoutSec : Nat := 2) :
    IO (TensorLean.SMT.SmtPipelineSummary × List DetectedBug) := do
  let some solverCmd ← TensorLean.SMT.findZ3Binary
    | return ({ enabled := true, solverAvailable := false }, [])
  let ntid := max 1 report.blockShape.size
  let mut drfQueried : Nat := 0
  let mut drfDisjoint : Nat := 0
  let mut drfSat : List (Nat × Nat × TensorLean.SMT.SmtModel) := []
  let mut drfUnknown : Nat := 0
  for q in report.drfReport.smtObligations.take maxDrfQueries do
    drfQueried := drfQueried + 1
    let script := TensorLean.SMT.encodeCrossThreadAliasQuery q ntid
    match ← TensorLean.SMT.runSolver script (some solverCmd) timeoutSec with
    | .unsat => drfDisjoint := drfDisjoint + 1
    | .sat _ model => drfSat := drfSat ++ [(q.event1Id, q.event2Id, model)]
    | .unknown _ | .error _ => drfUnknown := drfUnknown + 1

  let mut rankQueried : Nat := 0
  let mut rankProved : Nat := 0
  for obs in report.dlfReport.rankingObligations.take 8 do
    let (q1, q2) := TensorLean.SMT.encodeRankingQueries obs
    rankQueried := rankQueried + 1
    let r1 ← TensorLean.SMT.runSolver q1 (some solverCmd) timeoutSec
    let r2 ← TensorLean.SMT.runSolver q2 (some solverCmd) timeoutSec
    match r1, r2 with
    | .unsat, .unsat => rankProved := rankProved + 1
    | _, _ => pure ()

  let allEvents := report.traces.flatMap (·.events)
  let (smtBugs, bugQueries, bugSat) ←
    detectBugsWithSmt allEvents report.blockShape report.detectedBugs solverCmd maxBugQueries timeoutSec

  let summary : TensorLean.SMT.SmtPipelineSummary := {
    enabled := true
    solverAvailable := true
    solverPath := solverCmd
    drfQueried := drfQueried
    drfProvedDisjoint := drfDisjoint
    drfSatWitnesses := drfSat
    drfUnknown := drfUnknown
    rankingQueried := rankQueried
    rankingProved := rankProved
    bugQueries := bugQueries
    bugSatCount := bugSat
  }
  return (summary, smtBugs)

/-- IO-enabled pipeline entrypoint combining:
    1. Lean 4 `MetaM` `.olean` enrichment of official `Lowered.*` specs (when precompiled `.olean`s are on `LEAN_PATH`),
    2. Pure symbolic analysis (`runPipeline`), and
    3. Online Z3 SMT solving (`runOnlineSmt`) for DRF disjointness, ranking obligations, and `QF_BV` bug detection. -/
def runPipelineIO (k : Kernel) (layouts : List AffineLayout := [])
    (barSpecs : List BarrierSpec := [])
    (specInfo : Option TensorLean.Spec.OfficialSpecInfo := none)
    (sourceAsserts : TensorLean.Spec.SourceAssertBundle := .empty)
    (enableSmt : Bool := true) (enableMetaSpec : Bool := true) : IO (Except String PipelineReport) := do
  let (effSpecInfo, metaLoaded) ←
    if enableMetaSpec then
      match specInfo with
      | some sp =>
        if sp.externalSpecPath.isNone && sp.loweredModule.startsWith "Lowered." then
          match ← TensorLean.Spec.extractMetaMemSpecs sp.loweredModule (some sp.entryNamespace) with
          | .ok (m :: _) => pure (some (m.enrichOfficialSpecInfo sp), true)
          | _ => pure (some sp, false)
        else pure (some sp, false)
      | none => pure (none, false)
    else pure (specInfo, false)
  match runPipeline k layouts barSpecs effSpecInfo sourceAsserts with
  | .error e => return .error e
  | .ok baseReport =>
    let r0 := { baseReport with metaSpecLoaded := metaLoaded }
    if !enableSmt then
      return .ok { r0 with smtSummary := some { enabled := false, solverAvailable := false } }
    else
      let (smtSum, smtBugs) ← runOnlineSmt r0
      return .ok { r0 with
        smtSummary := some smtSum
        detectedBugs := r0.detectedBugs ++ smtBugs }

/-- Pretty summary of a `PipelineReport` for CLI output. -/
def PipelineReport.formatSummary (r : PipelineReport) : String :=
  let ppInfo := match r.pushPull with
    | some pp => s!"{pp.published.length} published batches, {pp.resolutions.length} resolved reads"
    | none => "skipped (HB cycle detected)"
  let specLine := match r.specInfo with
    | some sp =>
      let metaTag := if r.metaSpecLoaded then " [MetaM .olean]" else " [source-parsed]"
      s!"Official Spec   : {sp.loweredModule} ({sp.specShortName}, block={sp.blockShape.x}x{sp.blockShape.y}x{sp.blockShape.z}){metaTag}"
    | none => "Official Spec   : none (standalone PTX mode)"
  let smtLine := match r.smtSummary with
    | none => "SMT Online      : skipped (pure mode)"
    | some sm =>
      if !sm.enabled then "SMT Online      : disabled (--no-smt)"
      else if !sm.solverAvailable then "SMT Online      : unavailable (z3 not found)"
      else s!"SMT Online      : {sm.solverPath} | DRF {sm.drfProvedDisjoint}/{sm.drfQueried} unsat ({sm.drfSatWitnesses.length} sat, {sm.drfUnknown} unknown) | rank {sm.rankingProved}/{sm.rankingQueried} | bugBV {sm.bugSatCount}/{sm.bugQueries} sat"
  let bugLine :=
    if r.detectedBugs.isEmpty then
      "Bug candidates  : 0"
    else
      let titles := String.intercalate "; " (r.detectedBugs.map (·.title))
      s!"Bug candidates  : {r.detectedBugs.length} [{titles}]"
  let dlfKindLine := match r.dlfSynth with
    | some ds => s!"DLF ProofCore   : {reprStr ds.proofKind}"
    | none => "DLF ProofCore   : none"
  let epLine := match r.epochPushPull with
    | some ep => s!"Epoch Push-Pull : {ep.numEpochs} epochs, {ep.published.length} shared writes, {ep.resolvedReads.length} unified reads"
    | none => "Epoch Push-Pull : none"
  let ueLine := match r.unifiedExec with
    | some ue => s!"Unified Exec    : {ue.writes.length} writes ({ue.epochSubstitutedWrites} epoch-resolved, {ue.unresolvedCollectiveWrites} unresolved-collective, {ue.totalMemReadPlaceholders} memRead-placeholders) | transfers: {ue.dataCarryingTransfers} data, {ue.ownershipOnlyTransfers} ownership-only"
    | none => "Unified Exec    : none"
  let rwJoined := r.rewritePlans.filter (fun (_, _, _, p) => p.joined)
  let rwLine :=
    let closedW := (r.closedExec.map (·.writes.length)).getD 0
    s!"Closed / Rewrite: {closedW} global write candidates, {r.parsedSpecs.length} parsed f_math/f_machine outputs, {rwJoined.length}/{r.rewritePlans.length} RewriteCert joined"
  let unresolved := (r.closedExec.map (fun e => e.writes.filter (·.unresolvedCollective))).getD []
  let apLine := match r.asyncPipe with
    | some ap => s!"Async Pipeline  : {ap.diagnostic} (tma={ap.hasTma}, wgmma={ap.hasWgmma}, tcgen05={ap.hasTcgen05})"
    | none => "Async Pipeline  : none"
  let tcLine := match r.tensorCore with
    | some tc => s!"TensorCore Close: {tc.mmaAccums.length} MMA accum loops, {tc.tcMmaTiles.length} tcgen05 tiles, {tc.softCocycles.length} online-softmax cocycles"
    | none => "TensorCore Close: none"
  let tmaLine := match r.tmaWgmma with
    | some tw =>
      let schedNote := match r.tileSched with
        | some ts => s!", sched=({ts.numSMs} SMs, {ts.blockM}x{ts.blockN}, {ts.subBoxes}x[{ts.boxM}x{ts.boxN}], swzG={ts.swizzleGroup})"
        | none => ""
      s!"TMA/WGMMA Lift  : {r.specMeta.tmaLayouts.length} CUtensorMap layouts, {tw.tmaLoads.length} TMA loads, {tw.tmaStores.length} TMA stores, {tw.wgDescs.length} decoded WgDescs ({tw.swizzleMatchedCount} swizzle-matched), {tw.stmatrixCount} stmatrix{schedNote}"
    | none => "TMA/WGMMA Lift  : none"
  let numLine := match r.numericsSynth with
    | some ns => s!"Numerics Honest : exact={ns.exactCount}, verifiedFP={ns.verifiedFpCount}, unverified={ns.unverifiedCount} (allCertified={ns.allCertified})"
    | none => "Numerics Honest : none"
  let assertLine :=
    if r.sourceAsserts.isEmpty then "Source Asserts  : none supplied"
    else
      let cg := if r.sourceAsserts.codegenVerified then ", zero-codegen verified" else ""
      s!"Source Asserts  : {r.sourceAsserts.asserts.length} in-operator TENSORLEAN_ASSERTs ({r.sourceAsserts.sourceFile.getD ""}{cg})"
  let onlineLine := match r.onlineFailure with
    | some reason => s!"Online reduction: unsupported ({reason})"
    | none =>
      let rows := r.onlineLoops.flatMap (·.rows)
      let acc := rows.flatMap (·.accum)
      let initial := (r.onlineLoops.flatMap (·.firstSites)).length
      let drains := (r.onlineLoops.flatMap (·.drainSites)).length
      if rows.isEmpty then "Online reduction: no delayed loop detected"
      else s!"Online reduction: {r.onlineLoops.length} delayed loop(s), {rows.length} denominators, {acc.length} PV lanes, {initial} initial QK and {drains} drain PV sites (exact-real projection)"
  let lines := [
    s!"Kernel          : {r.kernelName}",
    specLine,
    onlineLine,
    if r.attentionBindings.isSome then "Output dataflow : SM90 LSE + BF16 O epilogue checked (static)" else "Output dataflow : no SM90 forward check",
    assertLine,
    bugLine,
    s!"CTA / Cluster   : ({r.blockShape.x}, {r.blockShape.y}, {r.blockShape.z}) / ({r.clusterShape.x}, {r.clusterShape.y}, {r.clusterShape.z})",
    s!"Flat PTX instrs : {r.numInstrs}",
    s!"Thread groups   : {r.numGroups}",
    s!"Symbolic events : {r.numEvents}",
    s!"Loops detected  : {r.numLoops} (invariants: {(r.solvedLoops.flatMap (·.invariants)).length}, rankings: {r.dlfReport.rankingObligations.length}, tripCounts: {(r.closedLoops.filter (·.tripCount.isSome)).length}, fpHints: {r.fpHints.length})",
    s!"HB graph edges  : {r.hbGraph.edges.length} (sync stamps: {r.hbGraph.stamps.length})",
    s!"DLF clean       : {r.dlfReport.isClean} (unfed waits: {r.dlfReport.unfedWaits.length}, cycles: {r.dlfReport.cycleNodes.length}, fence violations: {r.dlfReport.fenceViolations.length})",
    dlfKindLine,
    apLine,
    s!"DRF checked     : {r.drfReport.checkedPairs} pairs (definite races: {r.drfReport.definiteRaces.length}, SMT obligations: {r.drfReport.smtObligations.length})",
    smtLine,
    s!"Push-Pull       : {ppInfo}",
    epLine,
    ueLine,
    rwLine,
    s!"Unresolved collective writes: {unresolved.map (·.site)}",
    s!"LSE write sites : {r.attentionLseStores.map (·.site)} (no per-write value replay)",
    tcLine,
    tmaLine,
    s!"WGMMA box geometry: {r.initialWgBoxes.length} initial operand/box checks (concrete descriptor; read-from open)",
    s!"Initial TMA budgets: {r.initialTmaBudgets.length} checked byte totals (runtime phase open)",
    s!"Initial WGMMA waits: {r.initialWgWaits.length} operand/wait witnesses (control flow)",
    s!"Initial TMA destinations: {r.initialTmaSiblingCopies.length} disjoint ordered copy pairs",
    numLine,
    s!"Structural lift : {r.structural.liftedReads.length} reads, {r.structural.liftedWrites.length} writes"
  ]
  String.intercalate "\n" lines

end TensorLean.Check
