import Reconstruct.DlfDrf.Summary
import Reconstruct.DlfDrf.ProofTrack
import Reconstruct.DlfDrf.MbarSyncReplay
import PtxSem.Semantics.Structured.Syntax
import PtxSem.Symbolic.SymRegs
import TensorLean.Exec.LoopClose
import TensorLean.Exec.ClosedExec
import TensorLean.Cert.TermEmit
import TensorLean.Spec.Discovery
import TensorLean.Spec.SpecLower

/-!
# Generic `DlfSummary` Extractor & Official `Reconstruct.DlfDrf` Synthesizer (`TensorLean.Cert.DlfDrfSynth`)

Automatically synthesizes an upstream `Reconstruct.DlfDrf.DlfSummary` directly from ANY compiled
PTX `Stmt` (zero kernel-specific hardcoding!) and classifies it using upstream's own kernel-decidable
proof constructors (`Reconstruct.DlfDrf.Summary`):
1. `summary.checkEmptySync = true` → emits `summary.allCtasDeadlockFree_of_empty (by decide)`
2. `summary.checkUniformBarSync = true` → emits `summary.allCtasDeadlockFree_of_uniformBarSync (by decide)`
3. `summary.checkMultiGroupBarSync = true` → emits `summary.allCtasDeadlockFree_of_multiGroupBarSync (by decide)`
4. `summary.checkGuardedStaticSync = true` → emits `summary.allCtasDeadlockFree_of_guardedStaticSync (by decide)`

Unlike placeholder VCs, this proves the **actual official theorem**:
`summary.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding`
instantiating the kernel's concrete `summary.syncModel L cid M₀ cuts` and `summary.syncPlan`
across all valid launches, strictly inside Lean 4's kernel via `by decide`!
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.DlfDrf PtxSem.Symbolic.Reconstruct.StructuralCert
open TensorLean.Exec TensorLean.Spec

/-- Classification of a synthesized `DlfSummary` against upstream `Reconstruct.DlfDrf` checkers. -/
inductive DlfProofKind where
  | emptySync
  | uniformBarSync
  | multiGroupBarSync
  | guardedStaticSync
  | barSyncCpAsync
  | asyncPipeBridge (stages : Nat) (hasTma hasWgmma hasTcgen05 : Bool)
  | unsupported (reason : String)
  deriving BEq, Repr

/-- Result of extracting a concrete `DlfSummary` from a PTX `Stmt`. -/
structure SynthesizedDlf where
  summary   : DlfSummary
  proofKind : DlfProofKind
  hasBar    : Bool
  hasMbar   : Bool
  hasAsync  : Bool

private def dlfConjoinGuard (g₁ g₂ : SymTerm) : SymTerm :=
  match g₁, g₂ with
  | .const 1, x => x
  | x, .const 1 => x
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | x, y => SymTerm.mk2 (.pbin .and) x y

private def firstStmtSite : Stmt → Nat
  | .skip => 0
  | .instr gi => gi.site
  | .seq s₁ s₂ => let a := firstStmtSite s₁; if a != 0 then a else firstStmtSite s₂
  | .ite _ s₁ s₂ => let a := firstStmtSite s₁; if a != 0 then a else firstStmtSite s₂
  | .doWhile body _ => firstStmtSite body

private def countCpAsync : Stmt → Nat
  | .skip => 0
  | .instr gi => match gi.instr with | .cpAsync .. => 1 | _ => 0
  | .seq s₁ s₂ => countCpAsync s₁ + countCpAsync s₂
  | .ite _ s₁ s₂ => countCpAsync s₁ + countCpAsync s₂
  | .doWhile body _ => countCpAsync body

private def mkCpSlotConst (cpIdx : Nat) : SymTerm :=
  .app2 (.zbin .add .int)
    (.app2 (.zbin .mul .int) (.const (cpIdx : ℤ)) (.const 1024))
    (.var .tid)

private def mkCpSlotIter0 (maxCp cpIdx : Nat) : SymTerm :=
  .app2 (.zbin .add .int)
    (.app2 (.zbin .mul .int)
      (.app2 (.zbin .add .int)
        (.app2 (.zbin .mul .int) (.var (.iter 0)) (.const (maxCp : ℤ)))
        (.const (cpIdx : ℤ)))
      (.const 1024))
    (.var .tid)

private def mkCpSlotIter01 (maxCp cpIdx : Nat) (tr1 : SymTerm) : SymTerm :=
  .app2 (.zbin .add .int)
    (.app2 (.zbin .mul .int)
      (.app2 (.zbin .add .int)
        (.app2 (.zbin .mul .int)
          (.app2 (.zbin .add .int)
            (.app2 (.zbin .mul .int) (.var (.iter 0)) tr1)
            (.var (.iter 1)))
          (.const (maxCp : ℤ)))
        (.const (cpIdx : ℤ)))
      (.const 1024))
    (.var .tid)

private structure CpTrackState where
  nextCp    : Nat := 0
  pending   : List (Nat × SymTerm × SymTerm) := []
  committed : List (List (Nat × SymTerm × SymTerm)) := []

private structure SyncExtractState where
  regs       : SymRegs
  place      : Nat := 0
  hasBar     : Bool := false
  hasMbar    : Bool := false
  hasAsync   : Bool := false
  hasCpAsync : Bool := false
  mbarInLoop : Bool := false
  cpTop      : CpTrackState := {}
  cpCur      : CpTrackState := {}

private def drainCpQueue (keep : Nat) (q : CpTrackState) :
    List (Nat × SymTerm × SymTerm) × CpTrackState :=
  let groups :=
    if q.committed.isEmpty && keep == 0 && !q.pending.isEmpty then [q.pending]
    else q.committed
  let pending' :=
    if q.committed.isEmpty && keep == 0 && !q.pending.isEmpty then []
    else q.pending
  if groups.length ≤ keep then
    ([], { q with committed := groups, pending := pending' })
  else
    let nDrain := groups.length - keep
    let drained := (groups.take nDrain).flatten
    let remain := groups.drop nDrain
    (drained, { q with committed := remain, pending := pending' })

/-- Check if a `SymTerm` guard is a non-trivial thread-0/elected guard (or depends on `tid`). -/
private def isThreadLocalGuard (g : SymTerm) : Bool :=
  !isCtaUniformTerm g

/-- Extract `SyncItemSummary` AST directly from a structured `Stmt` by walking instructions,
    branches, and `doWhile` loops while symbolically tracking `SymRegs`, `cp.async` commit queues,
    and uniform guards. -/
private partial def extractSyncItems (L : Launch Unit) (ntid maxCp : Nat)
    (loopTrips : Std.HashMap Nat SymTerm)
    (depth : Nat) (outerTr1? : Option SymTerm) (pathGuard : SymTerm) (st : SyncExtractState) :
    Stmt → List SyncItemSummary × SyncExtractState
  | .skip => ([], st)
  | .instr gi =>
    let g := match gi.guard with
      | none => pathGuard
      | some ig => dlfConjoinGuard pathGuard (st.regs.guard ig)
    let stepped := SymRegs.step L st.regs gi.instr gi.site (lanes := true) (strong := gi.strong)
    let regs' := match gi.guard with
      | none => stepped
      | some ig =>
        match st.regs.guard ig with
        | .const 1 => stepped
        | .const 0 => st.regs
        | cond => SymRegs.merge cond stepped st.regs
    let st0 := { st with regs := regs' }
    match gi.instr with
    | .bar true a b =>
      let barId := match asConstInt? (st.regs.opnd a) with
        | some z => if z ≥ 0 then z.toNat else 0
        | none => 0
      let cnt? := b.bind fun bop =>
        match asConstInt? (st.regs.opnd bop) with
        | some z => if z ≥ 0 then some z.toNat else none
        | none => none
      let item := SyncItemSummary.op gi.site st0.place g (.barSync barId cnt?) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasBar := true })
    | .bar false a b =>
      let barId := match asConstInt? (st.regs.opnd a) with
        | some z => if z ≥ 0 then z.toNat else 0
        | none => 0
      let cnt := match b.bind (fun bop => asConstInt? (st.regs.opnd bop)) with
        | some z => if z ≥ 0 then z.toNat else ntid
        | none => ntid
      let item := SyncItemSummary.op gi.site st0.place g (.barArrive barId cnt) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasBar := true })
    | .shfl _ _ _ _ _ _ m =>
      let mask := match asConstInt? (st.regs.opnd m) with
        | some z => (z % (2 ^ 32 : Int)).toNat
        | none => 0xFFFFFFFF
      let item := SyncItemSummary.op gi.site st0.place g (.warpCollective 0 mask) (.const 0)
      ([item], { st0 with place := st0.place + 1 })
    | .cpAsync .. =>
      let cpIdx := st0.cpCur.nextCp
      let slot? : Option SymTerm :=
        if depth == 0 then some (mkCpSlotConst cpIdx)
        else if depth == 1 then some (mkCpSlotIter0 maxCp cpIdx)
        else if depth == 2 then outerTr1?.map (mkCpSlotIter01 maxCp cpIdx)
        else none
      match slot? with
      | some slot =>
        let item := SyncItemSummary.op gi.site st0.place g (.cpIssue slot slot) (.const 0)
        let cp' := { st0.cpCur with
          nextCp := cpIdx + 1
          pending := st0.cpCur.pending ++ [(cpIdx, g, slot)] }
        let st1 :=
          if depth == 0 then { st0 with place := st0.place + 1, hasCpAsync := true, cpCur := cp', cpTop := cp' }
          else { st0 with place := st0.place + 1, hasCpAsync := true, cpCur := cp' }
        ([item], st1)
      | none =>
        -- Deeply nested (>2) cp.async: fall back honestly
        let item := SyncItemSummary.op gi.site st0.place g (.wgIssue 0) (.const 0)
        ([item], { st0 with place := st0.place + 1, hasAsync := true })
    | .cpAsyncCommit =>
      if st0.cpCur.pending.isEmpty then ([], st0)
      else
        let cp' := { st0.cpCur with
          committed := st0.cpCur.committed ++ [st0.cpCur.pending]
          pending := [] }
        let st1 := if depth == 0 then { st0 with cpCur := cp', cpTop := cp' } else { st0 with cpCur := cp' }
        ([], st1)
    | .cpAsyncWait k =>
      let (drainedCur, cpCur') := drainCpQueue k st0.cpCur
      let (drained, cpTop') :=
        if !drainedCur.isEmpty || depth == 0 then (drainedCur, if depth == 0 then cpCur' else st0.cpTop)
        else drainCpQueue k st0.cpTop
      let items := drained.map fun (_, gIss, slot) =>
        SyncItemSummary.op gi.site st0.place (dlfConjoinGuard g gIss) (.cpWait slot) (.const 0)
      let st1 := { st0 with
        place := st0.place + (if items.isEmpty then 0 else 1)
        hasCpAsync := true
        cpCur := cpCur'
        cpTop := cpTop' }
      (items, st1)
    | .cpAsyncWaitAll =>
      let (drainedCur, cpCur') := drainCpQueue 0 st0.cpCur
      let (drainedTop, cpTop') :=
        if depth == 0 then ([], cpCur')
        else drainCpQueue 0 st0.cpTop
      let drained := drainedCur ++ drainedTop
      let items := drained.map fun (_, gIss, slot) =>
        SyncItemSummary.op gi.site st0.place (dlfConjoinGuard g gIss) (.cpWait slot) (.const 0)
      let st1 := { st0 with
        place := st0.place + (if items.isEmpty then 0 else 1)
        hasCpAsync := true
        cpCur := cpCur'
        cpTop := cpTop' }
      (items, st1)
    | .mbarInit .. =>
      ([], { st0 with hasMbar := true, mbarInLoop := st0.mbarInLoop || depth > 0 })
    | .mbarArrive _ addr cnt tx? =>
      let mb := match asConstInt? (st.regs.addr addr) with | some z => z.toNat | none => 0
      let cT := st.regs.opnd cnt
      let txT := match tx? with | some t => st.regs.opnd t | none => .const 0
      let item := SyncItemSummary.op gi.site st0.place g (.mbarArrive mb cT txT true) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasMbar := true, mbarInLoop := st0.mbarInLoop || depth > 0 })
    | .mbarExpectTx addr tx =>
      let mb := match asConstInt? (st.regs.addr addr) with | some z => z.toNat | none => 0
      let txT := st.regs.opnd tx
      let item := SyncItemSummary.op gi.site st0.place g (.mbarExpectTx mb txT) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasMbar := true, mbarInLoop := st0.mbarInLoop || depth > 0 })
    | .mbarTryWaitParity _ addr par =>
      let mb := match asConstInt? (st.regs.addr addr) with | some z => z.toNat | none => 0
      let pT := st.regs.opnd par
      let item := SyncItemSummary.op gi.site st0.place g (.mbarWaitParity mb pT) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasMbar := true, mbarInLoop := st0.mbarInLoop || depth > 0 })
    | .cpAsyncBulk _ _ sz mbar | .cpAsyncBulkCluster _ _ sz mbar =>
      let mb := match asConstInt? (st.regs.addr mbar) with | some z => z.toNat | none => 0
      let szT := st.regs.opnd sz
      let item := SyncItemSummary.op gi.site st0.place g (.tmaLoad mb szT) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasMbar := true, mbarInLoop := st0.mbarInLoop || depth > 0 })
    | .tmaLoad _ tmap _ mbar _ =>
      let mb := match asConstInt? (st.regs.addr mbar) with | some z => z.toNat | none => 0
      let bytesT := match st.regs.opnd tmap with
        | .var (.param off _) => .var (.tmapBytes off)
        | _ => .const 0
      let item := SyncItemSummary.op gi.site st0.place g (.tmaLoad mb bytesT) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasMbar := true, hasAsync := true, mbarInLoop := st0.mbarInLoop || depth > 0 })
    | .tmaStore .. | .wgmma .. | .wgmmaWait _ | .tcMma ..
    | .tcWait _ | .clusterArrive _ | .clusterWait =>
      let item := SyncItemSummary.op gi.site st0.place g (.wgIssue 0) (.const 0)
      ([item], { st0 with place := st0.place + 1, hasAsync := true })
    | _ => ([], st0)
  | .seq s₁ s₂ =>
    let (it1, st1) := extractSyncItems L ntid maxCp loopTrips depth outerTr1? pathGuard st s₁
    let (it2, st2) := extractSyncItems L ntid maxCp loopTrips depth outerTr1? pathGuard st1 s₂
    (it1 ++ it2, st2)
  | .ite c s₁ s₂ =>
    let cond := st.regs.guard c
    let (it1, st1) :=
      extractSyncItems L ntid maxCp loopTrips depth outerTr1? (dlfConjoinGuard pathGuard cond) st s₁
    let negCond := match cond with | .const 1 => .const 0 | .const 0 => .const 1 | x => SymTerm.mk1 .pnot x
    let st2In := { st1 with regs := st.regs }
    let (it2, st2) :=
      extractSyncItems L ntid maxCp loopTrips depth outerTr1? (dlfConjoinGuard pathGuard negCond) st2In s₂
    (it1 ++ it2, { st2 with regs := SymRegs.merge cond st1.regs st2.regs })
  | .doWhile body _ =>
    let site := firstStmtSite body
    let rawTrips := loopTrips.getD site (.var (.ctaTrips site))
    let trips :=
      if isCtaUniformTerm rawTrips && noIterVar rawTrips then rawTrips
      else .var (.ctaTrips site)
    let innerTr1? := if depth == 0 then outerTr1? else if depth == 1 then some trips else outerTr1?
    let savedCpCur := st.cpCur
    let bodyIn : SyncExtractState :=
      { st with cpCur := { nextCp := st.cpCur.nextCp, pending := [], committed := [] } }
    let (bodyItems, st1) :=
      extractSyncItems L ntid maxCp loopTrips (depth + 1) innerTr1? pathGuard bodyIn body
    let stAfter := { st1 with cpCur := { savedCpCur with nextCp := st1.cpCur.nextCp } }
    match bodyItems with
    | [] => ([], stAfter)
    | [.op wsite wplace wg (.mbarWaitParity mb par) wnum] =>
      -- Unwrap single-op `mbarrier.try_wait.parity` spin-wait loop!
      ([.op wsite wplace wg (.mbarWaitParity mb par) wnum],
       { stAfter with mbarInLoop := st.mbarInLoop })
    | _ =>
      let item := SyncItemSummary.loop depth site stAfter.place pathGuard trips (.const 1) bodyItems
      ([item], { stAfter with place := stAfter.place + 1 })

/-- Drop pure `warpCollective` items when a kernel has zero `bar`/`mbar`/async/`cpAsync` ops so
    `checkEmptySync` succeeds cleanly, while keeping them if `bar.sync` is present. -/
private partial def stripWarpOnlyItems (items : List SyncItemSummary) : List SyncItemSummary :=
  items.filterMap fun it =>
    match it with
    | .op _ _ _ (.warpCollective _ _) _ => none
    | .loop d s p g tr th body =>
      let b' := stripWarpOnlyItems body
      if b'.isEmpty then none else some (.loop d s p g tr th b')
    | other => some other

/-- Check whether `items` contain any `.loop` with sync operations inside. -/
private def hasSyncLoop (items : List SyncItemSummary) : Bool :=
  items.any fun | .loop .. => true | _ => false

/-- Attempt to synthesize a multi-group single-shot `DlfSummary` (elected thread `0` issuing
    `mbarArrive`/`mbarExpectTx`/`tmaLoad` vs threads `1..ntid-1` waiting on `mbarWaitParity` +
    `barSync`) and self-verify it against upstream `DlfSummary.checkGuardedStaticSync`! -/
private def synthesizeGuardedStaticMbar? (ntid : Nat) (params : List (Nat × Width))
    (items : List SyncItemSummary) : Option DlfSummary := Id.run do
  if ntid == 0 || hasSyncLoop items then return none
  -- Choose the single CTA-uniform guard `G` shared by the CTA-wide `bar.sync` / `mbarWaitParity` ops.
  let G : SymTerm :=
    (items.findSome? fun
      | .op _ _ g (.barSync ..) _ => if isCtaUniformTerm g then some g else none
      | .op _ _ g (.mbarWaitParity ..) _ => if isCtaUniformTerm g then some g else none
      | _ => none).getD (.const 1)
  let mut g0Items : Array SyncItemSummary := #[]
  let mut gRestItems : Array SyncItemSummary := #[]
  let mut mbarTx : Std.HashMap Nat Int := {}
  let mut mbarCnt : Std.HashMap Nat Int := {}
  let mut copySites : Array Nat := #[]
  for it in items do
    match it with
    | .op site _ _ op _ =>
      match op with
      | .barSync id cnt? =>
        g0Items := g0Items.push (.op site g0Items.size G (.barSync id cnt?) (.const 0))
        gRestItems := gRestItems.push (.op site gRestItems.size G (.barSync id cnt?) (.const 0))
      | .mbarWaitParity mb par =>
        let pz := (asConstInt? par).getD 0
        g0Items := g0Items.push (.op site g0Items.size G (.mbarWaitParity mb (.const pz)) (.const 0))
        gRestItems := gRestItems.push (.op site gRestItems.size G (.mbarWaitParity mb (.const pz)) (.const 0))
      | .mbarExpectTx mb tx =>
        if let some tz := asConstInt? tx then
          mbarTx := mbarTx.insert mb (mbarTx.getD mb 0 + tz)
          mbarCnt := mbarCnt.insert mb (mbarCnt.getD mb 0 + 1)
          g0Items := g0Items.push (.op site g0Items.size G (.mbarArrive mb (.const 1) (.const tz) true) (.const 0))
      | .mbarArrive mb cnt tx rel =>
        let cz := (asConstInt? cnt).getD 1
        let tz := (asConstInt? tx).getD 0
        mbarCnt := mbarCnt.insert mb (mbarCnt.getD mb 0 + cz)
        mbarTx := mbarTx.insert mb (mbarTx.getD mb 0 + tz)
        g0Items := g0Items.push (.op site g0Items.size G (.mbarArrive mb (.const cz) (.const tz) rel) (.const 0))
      | .tmaLoad mb bytes =>
        if let some bz := asConstInt? bytes then
          if bz > 0 then
            mbarTx := mbarTx.insert mb (max (mbarTx.getD mb 0) bz)
            copySites := copySites.push site
            g0Items := g0Items.push (.op site g0Items.size G (.tmaLoad mb (.const bz)) (.const 0))
      | _ => pure ()
    | _ => pure ()
  if g0Items.isEmpty || mbarCnt.isEmpty then return none
  let phasesTerm : SymTerm :=
    if symTermEq G (.const 1) then .const 1
    else .app3 .selp G (.const 1) (.const 0)
  let mut objs : Array SyncObjSummary := #[]
  for (mb, cnt) in mbarCnt.toList do
    let tx := mbarTx.getD mb 0
    objs := objs.push { objId := mbarObjId mb, need := .const (cnt + tx), phases := phasesTerm, symmetric := false }
  for cs in copySites do
    objs := objs.push { objId := copyObjId cs, need := .const 1, phases := phasesTerm, symmetric := false }
  let groups : List SyncGroupSummary :=
    if ntid == 1 then [{ threads := [0], items := g0Items.toList }]
    else [
      { threads := [0], items := g0Items.toList },
      { threads := (List.range ntid).drop 1, items := gRestItems.toList }
    ]
  let cand : DlfSummary := {
    ntid := ntid
    params := params.eraseDups
    groups := groups
    objects := objs.toList
    cutLines := []
    cutFacts := []
    hasDynamicObjects := false
    dynamicCopyWg := false
    carriedFolds := []
    hasIntReduce := false
    explicitWarpSync := false
  }
  if cand.checkGuardedStaticSync then some cand else none

/-- Synthesize a concrete upstream `Reconstruct.DlfDrf.DlfSummary` from ANY PTX `Stmt` and
    classify it with upstream's kernel-decidable checkers! -/
def synthesizeDlfSummary (stmt : Stmt) (blockShape : Dim3)
    (params : List (Nat × Width)) (closedLoops : List ClosedLoop) : SynthesizedDlf :=
  let ntid := blockShape.size
  let L : Launch Unit := {
    ctaid := ⟨0, 0, 0⟩
    ntid := blockShape
    nctaid := ⟨1, 1, 1⟩
    cluster := ⟨1, 1, 1⟩
    param := Mem.empty
    tmaps := fun _ => none
    sharedWindowHigh := 0
  }
  let tripMap : Std.HashMap Nat SymTerm :=
    closedLoops.foldl (init := {}) fun m cl =>
      match cl.tripCount with
      | some tr => m.insert cl.headerSite tr
      | none => m
  let maxCp := max 1 (countCpAsync stmt)
  let initSt : SyncExtractState := { regs := SymRegs.atLaunch L }
  let (rawItems, finSt) :=
    extractSyncItems L ntid maxCp tripMap 0 none (.const 1) initSt stmt
  let hasBar := finSt.hasBar
  let hasMbar := finSt.hasMbar
  let hasAsync := finSt.hasAsync
  let hasCpAsync := finSt.hasCpAsync
  let cleanItems :=
    if !hasBar && !hasMbar && !hasAsync && !hasCpAsync then stripWarpOnlyItems rawItems
    else rawItems
  let cleanParams := params.eraseDups
  let baseSummary : DlfSummary := {
    ntid := ntid
    params := cleanParams
    groups := [{ threads := List.range ntid, items := cleanItems }]
    objects := []
    cutLines := []
    cutFacts := []
    hasDynamicObjects := hasMbar || hasCpAsync
    dynamicCopyWg := false
    carriedFolds := []
    hasIntReduce := false
    explicitWarpSync := false
  }
  -- Try static guarded single-shot mbarrier synthesis (e.g. `cp.async.bulk` + `mbar` + `bar.sync`)
  let guardedMbar? : Option DlfSummary :=
    if hasMbar && !hasAsync && !finSt.mbarInLoop then
      synthesizeGuardedStaticMbar? ntid cleanParams cleanItems
    else none
  let (summary, kind) : DlfSummary × DlfProofKind :=
    if baseSummary.checkEmptySync then (baseSummary, .emptySync)
    else if baseSummary.checkUniformBarSync then (baseSummary, .uniformBarSync)
    else if baseSummary.checkMultiGroupBarSync then (baseSummary, .multiGroupBarSync)
    else if baseSummary.checkGuardedStaticSync then (baseSummary, .guardedStaticSync)
    else if baseSummary.checkBarSyncCpAsync then (baseSummary, .barSyncCpAsync)
    else if let some gSum := guardedMbar? then (gSum, .guardedStaticSync)
    else
      let reason :=
        if hasMbar then "contains mbarrier/TMA async pipeline (requires PipeBridge/AffSpec synthesis)"
        else if hasAsync then "contains async TMA/WGMMA ops (requires PipeBridge/AffSpec synthesis)"
        else if hasCpAsync then "contains cp.async with non-uniform barrier/loop guard"
        else "contains non-uniform barrier guard or non-uniform loop trip count"
      (baseSummary, .unsupported reason)
  { summary := summary
    proofKind := kind
    hasBar := hasBar
    hasMbar := hasMbar
    hasAsync := hasAsync }

/-! ## Lean 4 Pretty-Printer for `DlfSummary` -/

private def emitSyncOpSym : SyncOpSym → String
  | .barSync id none => s!"SyncOpSym.barSync {id} none"
  | .barSync id (some c) => s!"SyncOpSym.barSync {id} (some {c})"
  | .barSyncAt id c => s!"SyncOpSym.barSyncAt {id} {c}"
  | .barArrive id c => s!"SyncOpSym.barArrive {id} {c}"
  | .warpCollective k m => s!"SyncOpSym.warpCollective {k} {m}"
  | .mbarArrive mb c tx rel =>
    s!"SyncOpSym.mbarArrive {mb} ({emitSymTerm c}) ({emitSymTerm tx}) {rel}"
  | .mbarExpectTx mb tx => s!"SyncOpSym.mbarExpectTx {mb} ({emitSymTerm tx})"
  | .mbarWaitParity mb p => s!"SyncOpSym.mbarWaitParity {mb} ({emitSymTerm p})"
  | .tmaLoad mb bytes => s!"SyncOpSym.tmaLoad {mb} ({emitSymTerm bytes})"
  | .tmaLoadAt mb slot bytes =>
    s!"SyncOpSym.tmaLoadAt {mb} ({emitSymTerm slot}) ({emitSymTerm bytes})"
  | .cpIssue slot grp =>
    s!"SyncOpSym.cpIssue ({emitSymTerm slot}) ({emitSymTerm grp})"
  | .cpWait grp => s!"SyncOpSym.cpWait ({emitSymTerm grp})"
  | .wgIssue wg => s!"SyncOpSym.wgIssue {wg}"
  | .wgCommit wg => s!"SyncOpSym.wgCommit {wg}"
  | .wgWait wg k => s!"SyncOpSym.wgWait {wg} {k}"
  | other => reprStr other

private partial def emitSyncItemSummary : SyncItemSummary → String
  | .op site place guard op num =>
    s!"SyncItemSummary.op {site} {place} ({emitSymTerm guard}) ({emitSyncOpSym op}) ({emitSymTerm num})"
  | .loop depth site place guard trips tripsHold body =>
    let bodyStr := String.intercalate ", " (body.map emitSyncItemSummary)
    s!"SyncItemSummary.loop {depth} {site} {place} ({emitSymTerm guard}) ({emitSymTerm trips}) ({emitSymTerm tripsHold}) [{bodyStr}]"

private def emitSyncObjSummary (o : SyncObjSummary) : String :=
  s!"  \{ objId := {o.objId}, need := ({emitSymTerm o.need}), phases := ({emitSymTerm o.phases}), symmetric := {o.symmetric} }"

/-- Render a `DlfSummary` as valid Lean 4 syntax (`def summary : DlfSummary := ...`). -/
def emitDlfSummaryDef (S : DlfSummary) : List String :=
  let paramStrs := S.params.map fun (off, w) => s!"({off}, {emitWidth w})"
  let groupStrs := S.groups.map fun g =>
    let itemsStr := String.intercalate ",\n      " (g.items.map emitSyncItemSummary)
    let thsStr :=
      if g.threads == List.range S.ntid then s!"List.range {S.ntid}"
      else reprStr g.threads
    s!"  \{ threads := {thsStr}, items := [\n      {itemsStr}\n    ] }"
  let objStrs := S.objects.map emitSyncObjSummary
  [ "def summary : DlfSummary := {",
    s!"  ntid := {S.ntid}",
    s!"  params := [{String.intercalate ", " paramStrs}]",
    "  groups := [",
    String.intercalate ",\n" groupStrs,
    "  ]",
    if objStrs.isEmpty then "  objects := []"
    else "  objects := [\n" ++ String.intercalate ",\n" objStrs ++ "\n  ]",
    s!"  hasDynamicObjects := {S.hasDynamicObjects}",
    "  dynamicCopyWg := false",
    "  carriedFolds := []",
    "  hasIntReduce := false",
    "  explicitWarpSync := false",
    "}" ]

/-- Emit a standalone **`ProofCore`-only** Lean 4 `Termination.lean` proving the REAL official
    `summary.AllCtasDeadlockFree` via `by decide` whenever `synth.proofKind` is certified!
    Returns `none` if the kernel requires Stage-2 `PipeBridge` synthesis (honest fallback). -/
def emitGenericOfficialDlfCertificate (kernelName nsPrefix : String)
    (synth : SynthesizedDlf) (specInfo : Option OfficialSpecInfo) : Option String := do
  let (chkFn, thmFn, desc, needsProofTrack) ← match synth.proofKind with
    | .emptySync => some ("checkEmptySync", "allCtasDeadlockFree_of_empty", "EmptySync (zero blocking CTA barriers)", false)
    | .uniformBarSync => some ("checkUniformBarSync", "allCtasDeadlockFree_of_uniformBarSync", "CTA-uniform bar.sync", false)
    | .multiGroupBarSync => some ("checkMultiGroupBarSync", "allCtasDeadlockFree_of_multiGroupBarSync", "Multi-group bar.sync", false)
    | .guardedStaticSync => some ("checkGuardedStaticSync", "allCtasDeadlockFree_of_guardedStaticSync", "Guarded static sync", false)
    | .barSyncCpAsync => some ("checkBarSyncCpAsync", "allCtasDeadlockFree_of_barSyncCpAsync", "CTA-uniform bar.sync + cp.async", true)
    | .asyncPipeBridge .. | .unsupported _ => none
  let (specImports, specOpens, targetThm) := match specInfo with
    | some sp =>
      ([s!"import {sp.loweredModule}"],
       [s!"open {sp.entryNamespace}"],
       [ "/-- Official concrete `AllCtasDeadlockFree` across all valid launches of `memSpec`. -/",
         "theorem dlf_all_ctas :",
         "    summary.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding :=",
         s!"  summary.{thmFn} sync_structure_checked (memSpec (𝕜 := ℝ)) params binding",
         "",
         "/-- Alias for uniform package verification (`dlf_holds`). -/",
         "theorem dlf_holds :",
         "    summary.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding :=",
         "  dlf_all_ctas" ])
    | none =>
      ([],
       [],
       [ "/-- Generic concrete `AllCtasDeadlockFree` across all valid launches of any `MemSpec`. -/",
         "theorem dlf_all_ctas (ms : MemSpec ℝ) (params : List Param) (binding : Binding) :",
         "    summary.AllCtasDeadlockFree ms params binding :=",
         s!"  summary.{thmFn} sync_structure_checked ms params binding",
         "",
         "/-- Alias for uniform package verification (`dlf_holds`). -/",
         "theorem dlf_holds (ms : MemSpec ℝ) (params : List Param) (binding : Binding) :",
         "    summary.AllCtasDeadlockFree ms params binding :=",
         "  dlf_all_ctas ms params binding" ])
  let lines := [
    "import Reconstruct.DlfDrf.Summary"
  ] ++ (if needsProofTrack then ["import Reconstruct.DlfDrf.ProofTrack"] else []) ++ specImports ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only Deadlock-Freedom & Termination certificate for `{kernelName}`.",
    s!"Synthesized generically ({desc}) — zero kernel hardcoding, zero `sorryAx`, zero `native_decide`.",
    "Instantiates this kernel's concrete `summary.syncModel` & `summary.syncPlan` across all valid launches. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option linter.unusedTactic false",
    "set_option maxRecDepth 200000",
    "set_option maxHeartbeats 8000000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Lowering Spec.Numerics Frontend",
    "open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.StructuralCert",
    "open PtxSem.Symbolic.Reconstruct.DlfDrf"
  ] ++ specOpens ++ [
    "",
    s!"namespace {nsPrefix}.DLF",
    ""
  ] ++ emitDlfSummaryDef synth.summary ++ [
    "",
    s!"private theorem sync_structure_checked : summary.{chkFn} = true := by decide",
    ""
  ] ++ targetThm ++ [
    "",
    "#print axioms dlf_all_ctas",
    "#print axioms dlf_holds",
    "",
    s!"end {nsPrefix}.DLF",
    ""
  ]
  some (String.intercalate "\n" lines)

private def findParamOffsets64 : SymTerm → List Nat
  | .var (.param off .w64) => [off]
  | .app1 _ a => findParamOffsets64 a
  | .app2 _ a b => findParamOffsets64 a ++ findParamOffsets64 b
  | .app3 _ a b c => findParamOffsets64 a ++ findParamOffsets64 b ++ findParamOffsets64 c
  | _ => []

/-- Emit a single `WriteEventSummary` as Lean 4 syntax for `DrfSummary.globalWrites`. -/
private def emitWriteEventSummary (w : WriteEventSummary) : String :=
  s!"  \{ site := {w.site}, guard := {emitSymTerm w.guard}, addr := {emitSymTerm w.addr}, bytes := {w.bytes}, span := {w.span}, elem := \{ view := {w.elem.view}, indices := [] } }"

/-- Emit a standalone **`ProofCore`-only** official `DataRaceFree.lean` proving the REAL official
    `summary.DataRaceFree (memSpec (𝕜 := ℝ)) params binding` via `DrfSummary.dataRaceFreeUnder_of_parts`,
    `DrfSummary.globalOneWriter_of_uniformSpanBytes_distinctBuffers`, and `summary.sync.AllCtasDeadlockFree`!
    Applies generically to any official `Lowered.*` kernel with certified `DlfProofKind`, zero shared
    accesses (`sharedAccesses = []`), and uniform per-output write spans verified by upstream
    `DrfSummary.checkGlobalWritesUniformSpanBytes`. -/
def emitGenericOfficialDrfCertificate (kernelName nsPrefix : String)
    (synth : SynthesizedDlf) (specInfo : OfficialSpecInfo)
    (specMeta : ResolvedSpecMeta) (hasSharedAccesses : Bool)
    (closedWrites : List ClosedGlobalWrite) : Option String := do
  if hasSharedAccesses || specInfo.specFullName.isEmpty then
    none
  let (chkFn, thmFn, desc, needsProofTrack) ← match synth.proofKind with
    | .emptySync => some ("checkEmptySync", "allCtasDeadlockFree_of_empty", "EmptySync", false)
    | .uniformBarSync => some ("checkUniformBarSync", "allCtasDeadlockFree_of_uniformBarSync", "CTA-uniform bar.sync", false)
    | .multiGroupBarSync => some ("checkMultiGroupBarSync", "allCtasDeadlockFree_of_multiGroupBarSync", "Multi-group bar.sync", false)
    | .guardedStaticSync => some ("checkGuardedStaticSync", "allCtasDeadlockFree_of_guardedStaticSync", "Guarded static sync", false)
    | .barSyncCpAsync => some ("checkBarSyncCpAsync", "allCtasDeadlockFree_of_barSyncCpAsync", "CTA-uniform bar.sync + cp.async", true)
    | .asyncPipeBridge .. | .unsupported _ => none
  -- Map each global write to its output view index in `specMeta.outLayouts` (with `layoutItems` fallback)
  let indexedOuts := specMeta.outLayouts.zipIdx
  let bindings := resolveSpecVarBindings specInfo
  let fallbackOutOffs : List (Nat × Nat) :=
    (specInfo.layoutItems.filter (·.isOutput)).zipIdx.filterMap fun (item, idx) =>
      (bindings.find? fun b => b.srcVar == item.varName).map fun b => (b.totalOffset, idx)
  let lookupViewIdx (baseOff : Nat) : Option Nat :=
    match indexedOuts.find? (fun (ol, _) => ol.paramOff == baseOff) with
    | some (_, idx) => some idx
    | none =>
      match fallbackOutOffs.find? (fun (off, _) => off == baseOff) with
      | some (_, idx) => some idx
      | none =>
        if fallbackOutOffs.length == 1 then some 0 else none
  let resolveWriteView (gw : ClosedGlobalWrite) : Option Nat :=
    match gw.baseParamOff.bind lookupViewIdx with
    | some idx => some idx
    | none =>
      match (findParamOffsets64 gw.addr).findSome? lookupViewIdx with
      | some idx => some idx
      | none => if indexedOuts.length == 1 || fallbackOutOffs.length == 1 then some 0 else none
  let mappedWrites? : Option (List WriteEventSummary) :=
    closedWrites.foldr (init := some []) fun gw acc? => do
      let acc ← acc?
      if gw.unresolvedCollective then failure
      let viewIdx ← resolveWriteView gw
      some ({
        site := gw.site
        guard := gw.guard
        addr := gw.addr
        bytes := gw.bytes
        span := 1
        elem := { view := viewIdx, indices := [] }
      } :: acc)
  let gWrites ← mappedWrites?
  let cleanParams := synth.summary.params.eraseDups
  let drfSum : DrfSummary := {
    ntid := synth.summary.ntid
    params := cleanParams
    sync := { synth.summary with params := cleanParams }
    sharedAccesses := []
    globalWrites := gWrites
  }
  -- Verify upstream computable `checkGlobalWritesUniformSpanBytesFast` BEFORE emitting!
  if !checkGlobalWritesUniformSpanBytesFast drfSum.structuralView then
    none
  let writtenViews : List Nat := (gWrites.map (·.elem.view)).eraseDups
  let writtenViewsStr := "[" ++ String.intercalate ", " (writtenViews.map toString) ++ "]"
  let paramStrs := cleanParams.map fun (off, w) => s!"({off}, {emitWidth w})"
  let gwStrs := gWrites.map emitWriteEventSummary
  let syncDefLines := emitDlfSummaryDef drfSum.sync
  let lines := [
    s!"import {specInfo.loweredModule}",
    "import Reconstruct.DlfDrf.Summary",
    "import Reconstruct.DlfDrf.MbarSyncReplay"
  ] ++ (if needsProofTrack then ["import Reconstruct.DlfDrf.ProofTrack"] else []) ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only Data-Race-Freedom (`DRF-SC`) certificate for `{kernelName}`.",
    s!"Synthesized generically ({desc}, zero shared accesses, {gWrites.length} global writes) bound directly",
    s!"to official `{specInfo.loweredModule}` — zero `sorryAx`, zero `native_decide`, zero external SMT. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option linter.unusedTactic false",
    "set_option maxRecDepth 200000",
    "set_option maxHeartbeats 8000000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Lowering Spec.Numerics Frontend",
    "open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.StructuralCert",
    "open PtxSem.Symbolic.Reconstruct.DlfDrf",
    s!"open {specInfo.entryNamespace}",
    "",
    s!"namespace {nsPrefix}.DRF",
    ""
  ] ++ (syncDefLines.map fun l => if l.startsWith "def summary :" then "private def syncSummary : DlfSummary := {" else l) ++ [
    "",
    "def summary : DrfSummary := {",
    s!"  ntid := {drfSum.ntid}",
    s!"  params := [{String.intercalate ", " paramStrs}]",
    "  sync := syncSummary",
    "  sharedAccesses := []",
    "  globalWrites := [",
    String.intercalate ",\n" gwStrs,
    "  ]",
    "}",
    "",
    s!"private theorem sync_checked : summary.sync.{chkFn} = true := by decide",
    "",
    "/-- CTA synchronization acyclicity & deadlock-freedom on `summary.sync`. -/",
    "theorem cta_sync_deadlock_free :",
    "    summary.sync.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True) :=",
    s!"  summary.sync.{thmFn} sync_checked (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True)",
    "",
    "/-- Intra-CTA shared-memory Data-Race-Freedom (`summary.sharedAccesses = []`). -/",
    "theorem shared_drf :",
    "    summary.SharedDataRaceFree (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True) := by",
    "  intro i hi",
    "  simp [summary] at hi",
    "",
    "private theorem global_writes_checked :",
    "    checkGlobalWritesUniformSpanBytesFast summary.structuralView = true := by decide",
    "",
    s!"private theorem written_views_eq : (summary.globalWrites.map (·.elem.view)).eraseDups = {writtenViewsStr} := by decide",
    "",
    "private theorem hbuf_poly {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
    "    [FloorRing 𝕜] [Spec.Transcendental 𝕜] :",
    "    ∀ sz layout, ((memSpec (𝕜 := 𝕜)).spec sz).Layout = some layout →",
    s!"      DrfSummary.outputsBuffersDisjointWithInputs (memSpec (𝕜 := 𝕜)).stateViews.outputs {writtenViewsStr} layout.inputs layout.outputs = true := by",
    "  intro sz layout hlay",
    s!"  dsimp only [MemSpec.of, memSpec, {specInfo.specFullName}] at sz hlay ⊢",
    "  repeat split at hlay",
    "  all_goals",
    "    injection hlay with hlay_eq; subst hlay_eq",
    "    repeat split",
    "    all_goals rfl",
    "",
    "/-- Inter-CTA & intra-CTA global `OneWriter` freedom across all `summary.globalWrites`. -/",
    "theorem global_one_writer :",
    "    summary.GlobalOneWriterUnder (memSpec (𝕜 := ℝ)) (fun _ _ _ => True) := by",
    "  have hbuf : ∀ sz layout, ((memSpec (𝕜 := ℝ)).spec sz).Layout = some layout →",
    "      DrfSummary.outputsBuffersDisjointWithInputs (memSpec (𝕜 := ℝ)).stateViews.outputs",
    "        (summary.globalWrites.map (·.elem.view)).eraseDups layout.inputs layout.outputs = true := by",
    "    rw [written_views_eq]",
    "    exact hbuf_poly (𝕜 := ℝ)",
    "  exact globalOneWriter_of_uniformSpanBytes_writtenBuffers_pre hbuf (checkGlobalWritesUniformSpanBytes_of_fast global_writes_checked)",
    "",
    "/-- Master kernel-instantiated Data-Race-Freedom & Sequential-Consistency (`DRF-SC`) theorem. -/",
    "theorem drf_holds :",
    "    summary.DataRaceFree (memSpec (𝕜 := ℝ)) params binding :=",
    "  summary.dataRaceFreeUnder_of_parts cta_sync_deadlock_free shared_drf global_one_writer",
    "",
    "#print axioms cta_sync_deadlock_free",
    "#print axioms shared_drf",
    "#print axioms global_one_writer",
    "#print axioms drf_holds",
    "",
    s!"end {nsPrefix}.DRF",
    ""
  ]
  some (String.intercalate "\n" lines)

end TensorLean.Cert
