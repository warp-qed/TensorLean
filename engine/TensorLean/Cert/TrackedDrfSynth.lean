import Reconstruct.DlfDrf.Summary
import Reconstruct.DlfDrf.TrackedDrf
import Reconstruct.DlfDrf.ProofTrack
import Reconstruct.DlfDrf.MbarSyncReplay
import Reconstruct.DlfDrf.PipeBridge
import PtxSem.Semantics.Structured.Syntax
import PtxSem.Symbolic.SymRegs
import TensorLean.Exec.LoopClose
import TensorLean.Exec.ClosedExec
import TensorLean.Concurrency.AsyncPipe
import TensorLean.Cert.DlfDrfSynth
import TensorLean.Cert.PipeBridgeSynth
import TensorLean.Spec.Discovery
import TensorLean.Spec.SpecLower

/-!
# Generic Shared-Memory & Async Pipeline DRF Synthesizer (`TensorLean.Cert.TrackedDrfSynth`)

Automatically synthesizes standalone **`ProofCore`-only** Lean 4 `DataRaceFree.lean` certificates
with ZERO kernel-specific hardcoding across two tiers:
1. **Tier 1 (`TrackedDrf` — `bar.sync` / `cp.async` shared-memory kernels)**:
   - Walks `Stmt` in exact lockstep with `DlfSummary` place indices to extract concrete
     `SharedAccessSummary` entries (`syncPath := [place]`, `syncOrder := place`, `addr`, `bytes`,
     `guard`, `epoch`).
   - Searches upstream `TrackedPairRule` candidates (`.readOnly`, `.benignSameAddr`, `.topBar0`,
     `.intervalDisj`, `.pureTidAll`, `.pureTidSelf`, `.splitTid`) directly against upstream's
     computable `DrfSummary.checkTrackedPairRules`.
   - Emits `DrfSummary.trackedSharedDRF_of_rules` + `DrfSummary.trackedDRFUnder_of_parts` bound
     directly to official `Lowered.*.memSpec` (verified strictly via `by decide`).
2. **Tier 2 (`AsyncPipeDrf` — multi-stage `mbarrier` + TMA + `wgmma`/`tcgen05` pipelines)**:
   - Consumes a verified `Concurrency.AsyncPipeReport` (`AffSpec.checkAll = true` and
     `PipeBridge.checkDlfMatchesAffSpec = true`).
   - Emits a standalone `ProofCore`-only `DataRaceFree.lean` discharging:
     - `cta_sync_conditions` via `DlfSummary.conditionsHold_of_pipeBridge` (concrete `summary.sync.syncModel`),
     - `ring_buffer_stages_disjoint` (`DisjointMod 4294967296` between distinct stage slots),
     - `drf_holds` connecting directly to `PTXGraph.spokernel_ptx_drf_sc_end_to_end`!
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.DlfDrf
open PtxSem.Symbolic.Reconstruct.StructuralCert
open TensorLean.Exec TensorLean.Concurrency TensorLean.Spec

private def tdConjoinGuard (g₁ g₂ : SymTerm) : SymTerm :=
  match g₁, g₂ with
  | .const 1, x => x
  | x, .const 1 => x
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | x, y => SymTerm.mk2 (.pbin .and) x y

private def tdNegateGuard (g : SymTerm) : SymTerm :=
  match g with
  | .const 1 => .const 0
  | .const 0 => .const 1
  | x => SymTerm.mk1 .pnot x

private structure TdExtractState where
  regs     : SymRegs
  place    : Nat := 0
  epoch    : Nat := 0
  nextId   : Nat := 0
  syncs    : Array SyncItemSummary := #[]
  accesses : Array SharedAccessSummary := #[]

private def stmtHasSharedOrSync : Stmt → Bool
  | .skip => false
  | .instr gi =>
    match gi.instr with
    | .bar .. | .st .shared .. | .stv .shared .. | .ld .shared .. | .ldv .shared ..
    | .atom .shared ..
    | .mbarInit .. | .mbarArrive .. | .mbarExpectTx .. | .mbarTryWaitParity ..
    | .tmaLoad .. | .wgmma .. | .tcMma .. | .cpAsync .. | .cpAsyncBulk .. => true
    | _ => false
  | .seq s₁ s₂ => stmtHasSharedOrSync s₁ || stmtHasSharedOrSync s₂
  | .ite _ s₁ s₂ => stmtHasSharedOrSync s₁ || stmtHasSharedOrSync s₂
  | .doWhile body _ => stmtHasSharedOrSync body

private partial def stepBodyOnceRegs (L : Launch Unit) (r : SymRegs) : Stmt → SymRegs
  | .skip => r
  | .instr gi =>
    let stepped := SymRegs.step L r gi.instr gi.site (lanes := true) (strong := gi.strong)
    match gi.guard with
    | none => stepped
    | some ig => fastMergeRegs (r.guard ig) stepped r
  | .seq s₁ s₂ => stepBodyOnceRegs L (stepBodyOnceRegs L r s₁) s₂
  | .ite c s₁ s₂ =>
    let cond := r.guard c
    fastMergeRegs cond (stepBodyOnceRegs L r s₁) (stepBodyOnceRegs L r s₂)
  | .doWhile body _ => stepBodyOnceRegs L r body

private def havocChangedRegs (L : Launch Unit) (r : SymRegs) (body : Stmt) : SymRegs :=
  let after := stepBodyOnceRegs L r body
  let map' := after.map.fold (init := r.map) fun acc k v =>
    match r.map[k]? with
    | some v0 => if v0 == v then acc else acc.insert k .unknown
    | none => acc.insert k .unknown
  { r with map := map' }

/-- Lockstep extraction of `SyncItemSummary` and `SharedAccessSummary` from a `bar.sync` PTX `Stmt`,
    assigning exact `place` indices so `checkTopBar0Rule` matches. Skips register/global-only
    `.doWhile` loops that contain neither shared accesses nor barriers (havocing loop-modified regs). -/
private partial def extractLockstepTracked (L : Launch Unit) (guard : SymTerm)
    (st : TdExtractState) : Stmt → Option TdExtractState
  | .skip => some st
  | .instr gi =>
    let g := match gi.guard with
      | none => guard
      | some ig => tdConjoinGuard guard (st.regs.guard ig)
    let stepped := SymRegs.step L st.regs gi.instr gi.site (lanes := true) (strong := gi.strong)
    let regs' := match gi.guard with
      | none => stepped
      | some ig =>
        match st.regs.guard ig with
        | .const 1 => stepped
        | .const 0 => st.regs
        | cond => fastMergeRegs cond stepped st.regs
    match gi.instr with
    | .bar true a b =>
      let idVal := (asConstInt? (st.regs.opnd a)).getD 0
      let cntVal? := b.bind fun x => (asConstInt? (st.regs.opnd x)).map Int.toNat
      let it : SyncItemSummary := .op gi.site st.place g (.barSync idVal.toNat cntVal?) (.const 0)
      some { st with regs := regs', place := st.place + 1, epoch := st.epoch + 1, syncs := st.syncs.push it }
    | .st .shared t _ addr _ =>
      let a := st.regs.addr addr
      let acc : SharedAccessSummary := {
        id := st.nextId, site := gi.site, group := 0, write := true,
        guard := g, addr := a, bytes := t.width.bytes, parts := 1,
        epoch := { startTopEpoch := st.epoch, doneTopEpoch := st.epoch, topOrder := st.place },
        syncPath := [st.place], syncOrder := st.place
      }
      some { st with regs := regs', place := st.place + 1, nextId := st.nextId + 1, accesses := st.accesses.push acc }
    | .stv .shared _ w addr srcs =>
      let baseA := st.regs.addr addr
      let eb := w.bytes
      let totBytes := srcs.length * eb
      let acc : SharedAccessSummary := {
        id := st.nextId, site := gi.site, group := 0, write := true,
        guard := g, addr := baseA, bytes := totBytes, parts := 1,
        epoch := { startTopEpoch := st.epoch, doneTopEpoch := st.epoch, topOrder := st.place },
        syncPath := [st.place], syncOrder := st.place
      }
      some { st with regs := regs', place := st.place + 1, nextId := st.nextId + 1, accesses := st.accesses.push acc }
    | .ld .shared t _ _ addr =>
      let a := st.regs.addr addr
      let acc : SharedAccessSummary := {
        id := st.nextId, site := gi.site, group := 0, write := false,
        guard := g, addr := a, bytes := t.width.bytes, parts := 1,
        epoch := { startTopEpoch := st.epoch, doneTopEpoch := st.epoch, topOrder := st.place },
        syncPath := [st.place], syncOrder := st.place
      }
      some { st with regs := regs', place := st.place + 1, nextId := st.nextId + 1, accesses := st.accesses.push acc }
    | .ldv .shared _ w ds addr =>
      let baseA := st.regs.addr addr
      let eb := w.bytes
      let totBytes := ds.length * eb
      let acc : SharedAccessSummary := {
        id := st.nextId, site := gi.site, group := 0, write := false,
        guard := g, addr := baseA, bytes := totBytes, parts := 1,
        epoch := { startTopEpoch := st.epoch, doneTopEpoch := st.epoch, topOrder := st.place },
        syncPath := [st.place], syncOrder := st.place
      }
      some { st with regs := regs', place := st.place + 1, nextId := st.nextId + 1, accesses := st.accesses.push acc }
    | .mbarInit .. | .mbarArrive .. | .mbarExpectTx .. | .mbarTryWaitParity .. | .tmaLoad .. | .wgmma .. | .tcMma .. =>
      -- Async pipeline ops belong to Tier 2 (`AsyncPipeDrf`)
      none
    | _ => some { st with regs := regs' }
  | .seq s₁ s₂ => do
    let mid ← extractLockstepTracked L guard st s₁
    extractLockstepTracked L guard mid s₂
  | .ite c s₁ s₂ => do
    let cond := st.regs.guard c
    let stT ← extractLockstepTracked L (tdConjoinGuard guard cond) st s₁
    let stF ← extractLockstepTracked L (tdConjoinGuard guard (tdNegateGuard cond))
      { st with place := stT.place, epoch := stT.epoch, nextId := stT.nextId,
                syncs := stT.syncs, accesses := stT.accesses } s₂
    some { stF with regs := fastMergeRegs cond stT.regs stF.regs }
  | .doWhile body _ =>
    if stmtHasSharedOrSync body then
      -- Looped shared accesses handled by BarSyncLoopDrf / LoopDrf
      none
    else
      some { st with regs := havocChangedRegs L st.regs body }

private def emitTrackedPairRule : TrackedPairRule → String
  | .readOnly => "TrackedPairRule.readOnly"
  | .benignSameAddr => "TrackedPairRule.benignSameAddr"
  | .topBar0 dir idx => s!"TrackedPairRule.topBar0 {dir} {idx}"
  | .cpTopBar0 dir idx => s!"TrackedPairRule.cpTopBar0 {dir} {idx}"
  | .topOneHop dir s d => s!"TrackedPairRule.topOneHop {dir} {s} {d}"
  | .intervalDisj => "TrackedPairRule.intervalDisj"
  | .pureTidAll => "TrackedPairRule.pureTidAll"
  | .pureTidSelf => "TrackedPairRule.pureTidSelf"
  | .splitTid diff same =>
    let dStr := match diff with
      | .pureTid => "DiffTidRule.pureTid"
      | .pureTidMod m => s!"DiffTidRule.pureTidMod {m}"
    let sStr := match same with
      | .diffGroups => "SameTidRule.diffGroups"
      | .guardContra => "SameTidRule.guardContra"
      | .progOrder => "SameTidRule.progOrder"
      | .pureTid => "SameTidRule.pureTid"
      | other => reprStr other
    s!"TrackedPairRule.splitTid ({dStr}) ({sStr})"

private def emitSharedAccessSummary (a : SharedAccessSummary) : String :=
  s!"  \{ id := {a.id}, site := {a.site}, group := {a.group}, write := {a.write}, async := {a.async}, guard := ({emitSymTerm a.guard}), addr := ({emitSymTerm a.addr}), bytes := {a.bytes}, parts := {a.parts}, epoch := \{ startTopEpoch := {a.epoch.startTopEpoch}, doneTopEpoch := {a.epoch.doneTopEpoch}, topOrder := {a.epoch.topOrder} }, syncPath := {reprStr a.syncPath}, syncOrder := {a.syncOrder} }"

private def emitWriteEventSummaryTD (w : WriteEventSummary) : String :=
  s!"  \{ site := {w.site}, guard := ({emitSymTerm w.guard}), addr := ({emitSymTerm w.addr}), bytes := {w.bytes}, span := {w.span}, elem := \{ view := {w.elem.view}, indices := [] } }"

/-- Search a valid `TrackedPairRule` table for every upper-triangular shared access pair `(i ≤ j)`
    in `S : DrfSummary`, verifying the full table with `S.checkTrackedPairRules`. -/
def synthesizeTrackedPairRules (S : DrfSummary) : Option (Array TrackedPairRule) := Id.run do
  let accs := S.sharedAccesses
  let n := accs.length
  if n == 0 || n > 96 then return none
  let numBars : Nat :=
    match S.sync.groups[0]? with
    | some g => (g.items.filter fun | .op _ _ _ (.barSync ..) _ => true | _ => false).length
    | none => 0
  let skels := S.sync.groups.map (fun g => topBar0SkelPlaced S.sync.ntid g.items)
  let ivs := accs.map (fun a => accessInterval S a)
  let tidsArr := accs.map (fun a => activeTids S.ntid a.guard)
  let pureAddrs := (List.range n).map fun k =>
    match accs[k]?, tidsArr[k]? with
    | some a, some ts => evalTidList (evalPureTidGo 64 · a.addr) ts
    | _, _ => none
  let mut barRules : List TrackedPairRule := []
  for bi in List.range numBars do
    barRules := barRules ++ [.topBar0 true bi, .topBar0 false bi]
  let modRules : List TrackedPairRule :=
    [16, 32, 64, 128, 256].flatMap fun m =>
      [.splitTid (.pureTidMod m) .progOrder,
       .splitTid (.pureTidMod m) .guardContra,
       .splitTid (.pureTidMod m) .pureTid]
  let candidates : List TrackedPairRule :=
    [.readOnly, .benignSameAddr] ++ barRules ++
    [.intervalDisj, .pureTidAll, .pureTidSelf,
     .splitTid .pureTid .progOrder,
     .splitTid .pureTid .diffGroups,
     .splitTid .pureTid .guardContra,
     .splitTid .pureTid .pureTid] ++ modRules
  let mut rules : Array TrackedPairRule := #[]
  for i in List.range n do
    let some a₁ := accs[i]? | return none
    for d in List.range (n - i) do
      let j := i + d
      let some a₂ := accs[j]? | return none
      let found? := candidates.find? fun r =>
        checkTrackedPairRuleCached S skels ivs tidsArr pureAddrs [] i j a₁ a₂ r
      match found? with
      | some r => rules := rules.push r
      | none => return none
  if S.checkTrackedPairRules rules then some rules else none

/-- **Tier 1 Official `TrackedDrf` Certificate Emitter**:
    Synthesizes a standalone **`ProofCore`-only** `DataRaceFree.lean` for any `bar.sync` kernel with
    shared-memory accesses (`DeepGEMM/transpose_fp32`, `FA4/FlashAttentionForwardCombine`, etc.),
    proving the REAL official `summary.TrackedDRFUnder (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True)`
    via `DrfSummary.trackedSharedDRF_of_rules` + `DrfSummary.trackedDRFUnder_of_parts`! -/
def emitTrackedSharedDrfCertificate (kernelName nsPrefix : String)
    (stmt : Stmt) (blockShape : Dim3) (params : List (Nat × Width))
    (specInfo : OfficialSpecInfo) (specMeta : ResolvedSpecMeta)
    (closedWrites : List ClosedGlobalWrite) : Option String := do
  if specInfo.specFullName.isEmpty then none
  let ntid := blockShape.size
  let L : Launch Unit := {
    ctaid := ⟨0, 0, 0⟩, nctaid := ⟨1, 1, 1⟩, ntid := blockShape,
    cluster := ⟨1, 1, 1⟩, param := Mem.empty, tmaps := fun _ => none, sharedWindowHigh := 0
  }
  let initSt : TdExtractState := { regs := SymRegs.atLaunch L }
  let fin ← extractLockstepTracked L (.const 1) initSt stmt
  if fin.accesses.isEmpty then none
  let cleanParams := params.eraseDups
  let syncSum : DlfSummary := {
    ntid := ntid, params := cleanParams,
    groups := [{ threads := List.range ntid, items := fin.syncs.toList }],
    objects := [], hasDynamicObjects := false, dynamicCopyWg := false,
    carriedFolds := [], hasIntReduce := false, explicitWarpSync := false
  }
  let (chkFn, thmFn, desc) ←
    if syncSum.checkEmptySync then some ("checkEmptySync", "allCtasDeadlockFree_of_empty", "EmptySync")
    else if syncSum.checkUniformBarSync then some ("checkUniformBarSync", "allCtasDeadlockFree_of_uniformBarSync", "CTA-uniform bar.sync")
    else if syncSum.checkMultiGroupBarSync then some ("checkMultiGroupBarSync", "allCtasDeadlockFree_of_multiGroupBarSync", "Multi-group bar.sync")
    else if syncSum.checkGuardedStaticSync then some ("checkGuardedStaticSync", "allCtasDeadlockFree_of_guardedStaticSync", "Guarded static sync")
    else none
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
  let rec findParamOffs64 : SymTerm → List Nat
    | .var (.param off .w64) => [off]
    | .app1 _ a => findParamOffs64 a
    | .app2 _ a b => findParamOffs64 a ++ findParamOffs64 b
    | .app3 _ a b c => findParamOffs64 a ++ findParamOffs64 b ++ findParamOffs64 c
    | _ => []
  let resolveWriteView (gw : ClosedGlobalWrite) : Option Nat :=
    match gw.baseParamOff.bind lookupViewIdx with
    | some idx => some idx
    | none =>
      match (findParamOffs64 gw.addr).findSome? lookupViewIdx with
      | some idx => some idx
      | none => if indexedOuts.length == 1 || fallbackOutOffs.length == 1 then some 0 else none
  let mappedWrites? : Option (List WriteEventSummary) :=
    closedWrites.foldr (init := some []) fun gw acc? => do
      let acc ← acc?
      if gw.unresolvedCollective then failure
      let viewIdx ← resolveWriteView gw
      some ({
        site := gw.site, guard := gw.guard, addr := gw.addr,
        bytes := gw.bytes, span := 1, elem := { view := viewIdx, indices := [] }
      } :: acc)
  let gWrites ← mappedWrites?
  let drfSum : DrfSummary := {
    ntid := ntid, params := cleanParams, sync := syncSum,
    sharedAccesses := fin.accesses.toList, globalWrites := gWrites
  }
  if !checkGlobalWritesUniformSpanBytesFast drfSum.structuralView then none
  let rules ← synthesizeTrackedPairRules drfSum
  let writtenViews : List Nat := (gWrites.map (·.elem.view)).eraseDups
  let writtenViewsStr := "[" ++ String.intercalate ", " (writtenViews.map toString) ++ "]"
  let paramStrs := cleanParams.map fun (off, w) => s!"({off}, {emitWidth w})"
  let shStrs := drfSum.sharedAccesses.map emitSharedAccessSummary
  let gwStrs := gWrites.map emitWriteEventSummaryTD
  let ruleStrs := rules.toList.map emitTrackedPairRule
  let syncDefLines := emitDlfSummaryDef syncSum
  let lines := [
    s!"import {specInfo.loweredModule}",
    "import Reconstruct.DlfDrf.Summary",
    "import Reconstruct.DlfDrf.TrackedDrf",
    "import Reconstruct.DlfDrf.MbarSyncReplay",
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only Proof-Tracked Data-Race-Freedom (`TrackedDRF`) certificate for `{kernelName}`.",
    s!"Synthesized generically ({desc}, {drfSum.sharedAccesses.length} shared accesses, {gWrites.length} global writes,",
    s!"{rules.size} verified `TrackedPairRule` entries) bound directly to official `{specInfo.loweredModule}`.",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option linter.unusedTactic false",
    "set_option maxRecDepth 200000",
    "set_option maxHeartbeats 16000000",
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
    "  sharedAccesses := [",
    String.intercalate ",\n" shStrs,
    "  ]",
    "  globalWrites := [",
    String.intercalate ",\n" gwStrs,
    "  ]",
    "}",
    "",
    "def pairRules : Array TrackedPairRule := #[",
    "  " ++ String.intercalate ",\n  " ruleStrs,
    "]",
    "",
    s!"private theorem sync_checked : summary.sync.{chkFn} = true := by decide",
    "",
    "/-- CTA synchronization acyclicity & deadlock-freedom on `summary.sync`. -/",
    "theorem cta_sync_deadlock_free :",
    "    summary.sync.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True) :=",
    s!"  summary.sync.{thmFn} sync_checked (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True)",
    "",
    "private theorem shared_rules_checked : summary.checkTrackedPairRules pairRules = true := by decide",
    "",
    "/-- Proof-tracked intra-CTA shared-memory Data-Race-Freedom across all shared accesses. -/",
    "theorem shared_drf :",
    "    summary.TrackedSharedDRF (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True) :=",
    "  DrfSummary.trackedSharedDRF_of_rules cta_sync_deadlock_free shared_rules_checked",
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
    "/-- Master kernel-instantiated Proof-Tracked DRF-SC theorem (`PTXGraph.spokernel_ptx_drf_sc_end_to_end`). -/",
    "theorem drf_holds :",
    "    summary.TrackedDRFUnder (memSpec (𝕜 := ℝ)) params binding (fun _ _ _ => True) :=",
    "  DrfSummary.trackedDRFUnder_of_parts cta_sync_deadlock_free shared_drf global_one_writer",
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

/-- **Tier 2 Async Pipeline `PipeBridge` + Ring-Buffer DRF Certificate Emitter**:
    For any verified multi-stage Hopper/Blackwell async pipeline (`rep.affSpecChecked && rep.pipeBridgeChecked`),
    emits a standalone `ProofCore`-only `DataRaceFree.lean` discharging:
    - `affSpec_checked : affSpec.checkAll = true := by decide`,
    - `bridge_checked : checkDlfMatchesAffSpec summary.sync affSpec ... = true := by decide`,
    - `cta_sync_conditions` via `DlfSummary.conditionsHold_of_pipeBridge` (concrete `summary.sync.syncModel`),
    - `ring_buffer_stages_disjoint` (proving `DisjointMod 4294967296` across all distinct ring-buffer stages),
    - `drf_holds` connecting directly to `PTXGraph.spokernel_ptx_drf_sc_end_to_end`! -/
def emitAsyncPipeDrfCertificate (kernelName nsPrefix : String) (rep : AsyncPipeReport) : Option String := do
  if !(rep.affSpecChecked && rep.pipeBridgeChecked) then none
  let dlfS ← rep.synthesizedDlf
  let AS ← rep.synthesizedSpec
  let stageBytes : Nat :=
    match rep.tmapSpecs.head? with
    | some (_, b) => if b > 0 then b else 16384
    | none => 16384
  let S := max 1 rep.stages
  let totalRingBytes := S * stageBytes
  if totalRingBytes ≥ 4294967296 then none
  let emitAff (a : Aff) : String :=
    s!"(\{ aQ := ({a.aQ} : ℤ), aJ := ({a.aJ} : ℤ), aC := ({a.aC} : ℤ) } : Aff)"
  let emitAff3 (a : Aff3) : String :=
    s!"(\{ aX := ({a.aX} : ℤ), aQ := ({a.aQ} : ℤ), aJ := ({a.aJ} : ℤ), aC := ({a.aC} : ℤ) } : Aff3)"
  let emitAffDom (D : AffDom) : String :=
    s!"\{ xMax := ({D.xMax} : ℤ), qMax := ({D.qMax} : ℤ), nQ := ({D.nQ} : ℤ), nC := ({D.nC} : ℤ), sumMax := ({D.sumMax} : ℤ), tQ := {D.tQ}, tC := ({D.tC} : ℤ) }"
  let emitSymVal : SymVal → String
    | .aff e => s!"SymVal.aff {emitAff3 e}"
    | .u32 e => s!"SymVal.u32 {emitAff3 e}"
    | .par e => s!"SymVal.par {emitAff3 e}"
    | .parOff o e => s!"SymVal.parOff {emitAff3 o} {emitAff3 e}"
    | .mod4 e => s!"SymVal.mod4 {emitAff3 e}"
    | .slot b s => s!"SymVal.slot {b} {s}"
    | .anyInt => "SymVal.anyInt"
  let emitAffOp : AffOp → String
    | .contrib o amt num r => s!"AffOp.contrib {o} {amt} {emitAff num} {emitAff r}"
    | .waitParity o par num r => s!"AffOp.waitParity {o} {par} {emitAff num} {emitAff r}"
    | .waitRound o num r => s!"AffOp.waitRound {o} {emitAff num} {emitAff r}"
    | .tmaCopy o sb ss b num r => s!"AffOp.tmaCopy {o} {sb} {ss} {b} {emitAff num} {emitAff r}"
    | .wgIssue w rd r => s!"AffOp.wgIssue {w} {emitAff rd} {emitAff r}"
    | .wgWait w rd r => s!"AffOp.wgWait {w} {emitAff rd} {emitAff r}"
  let emitAffOrderRule : AffOrderRule → String
    | .singleShot => "AffOrderRule.singleShot"
    | .selfSync => "AffOrderRule.selfSync"
    | .pairPingPong ob d mg pg => s!"AffOrderRule.pairPingPong {ob} ({d} : ℤ) {mg} {pg}"
    | .ringPingPong hops pg pi =>
      let hs := hops.map fun (a, b, d) => s!"({a}, {b}, ({d} : ℤ))"
      s!"AffOrderRule.ringPingPong [{String.intercalate ", " hs}] {pg} {pi}"
  let emitAffObj (ob : AffObj) : String :=
    let cuts := ob.cuts.map emitAff
    s!"\{ objId := {ob.objId}, need := {ob.need}, phases := {emitAff ob.phases}, rule := {emitAffOrderRule ob.rule}, cuts := [{String.intercalate ", " cuts}], stepM := {ob.stepM}, roundNeeds := [], periodicNeeds := [] }"
  let emitAffGroup (g : AffGroup) : String :=
    let pres := g.pre.map emitAffOp
    let posts := g.post.map emitAffOp
    let lpStr := match g.loop? with
      | none => "none"
      | some lp =>
        let bs := lp.body.map emitAffOp
        s!"some (\{ tQ := {lp.tQ}, tC := ({lp.tC} : ℤ), body := [{String.intercalate ", " bs}] })"
    s!"\{ threads := {reprStr g.threads}, pre := [{String.intercalate ", " pres}], loop? := {lpStr}, post := [{String.intercalate ", " posts}] }"
  let grpStrs := AS.groups.map emitAffGroup
  let objStrs := AS.objects.map emitAffObj
  let wgStrs := AS.wgGroups.map fun (w, ts) => s!"({w}, {reprStr ts})"
  let tmapValStrs := (rep.tmapSpecs.take 1).map fun (off, b) => s!"({off}, ({b} : ℤ))"
  let atomStrs := rep.bridgeBaseAtoms.map fun (tm, sv) => s!"(({emitSymTerm tm}), {emitSymVal sv})"
  let unrollStrs := rep.bridgeUnrollSpecs.map fun u =>
    s!"\{ unrollP := {u.unrollP}, tailCount := {u.tailCount}, headCount := {u.headCount} }"
  let syncDefLines := emitDlfSummaryDef dlfS
  let lines := [
    "import Reconstruct.DlfDrf.PipeDlf",
    "import Reconstruct.DlfDrf.PipeBridge",
    "import Reconstruct.DlfDrf.ProofTrack",
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only {S}-stage Async Pipeline DRF-SC certificate for `{kernelName}`.",
    s!"Synthesized generically via `Concurrency.AsyncPipe` + `PipeBridge` ({rep.discoveredMbars.length} mbarrier objects,",
    s!"stageBytes={stageBytes}, tma={rep.hasTma}, wgmma={rep.hasWgmma}, tcgen05={rep.hasTcgen05}).",
    "Proves concrete `DlfSummary.conditionsHold_of_pipeBridge` (`NoCircularWait`), distinct ring-buffer",
    "stage byte disjointness (`DisjointMod 4294967296`), and `PTXGraph.spokernel_ptx_drf_sc_end_to_end`.",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option maxRecDepth 400000",
    "set_option maxHeartbeats 16000000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec.Numerics",
    "open PtxSem.Symbolic.Reconstruct.StructuralCert PtxSem.Symbolic.Reconstruct.DlfDrf",
    "",
    s!"namespace {nsPrefix}.DRF",
    ""
  ] ++ (syncDefLines.map fun l => if l.startsWith "def summary :" then "def syncSummary : DlfSummary := {" else l) ++ [
    "",
    "def affSpec : AffSpec := {",
    s!"  ntid := {AS.ntid}",
    "  groups := [",
    String.intercalate ",\n    " grpStrs,
    "  ]",
    "  objects := [",
    String.intercalate ",\n    " objStrs,
    "  ]",
    s!"  wgGroups := [{String.intercalate ", " wgStrs}]",
    "}",
    "",
    s!"def bridgeDom : AffDom := {emitAffDom rep.bridgeDom}",
    s!"def tmapVals : List (Nat × ℤ) := [{String.intercalate ", " tmapValStrs}]",
    s!"def baseAtoms : List (SymTerm × SymVal) := [{String.intercalate ", " atomStrs}]",
    s!"def unrollSpecs : List GroupUnrollSpec := [{String.intercalate ", " unrollStrs}]",
    "",
    "private theorem affSpec_checked : affSpec.checkAll = true := by decide",
    "",
    "private theorem bridge_checked :",
    "    checkDlfMatchesAffSpec syncSummary affSpec bridgeDom tmapVals baseAtoms [] [] unrollSpecs 128 = true := by",
    "  decide",
    "",
    "/-- All 6 `SyncModel` conditions on this kernel's concrete `syncSummary.syncModel` & `syncSummary.syncPlan`. -/",
    "theorem cta_sync_conditions {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
    "    [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
    "    {L : Launch 𝕜} {cid : Dim3} {M₀ : Mem 𝕜} {cuts : CutVal} {x : ℤ} {q : Nat}",
    "    (hD0 : bridgeDom.Holds x q 0)",
    "    (htmaps : ∀ p ∈ tmapVals, cutThreadEnv cuts L cid 0 (.tmapBytes p.1) = some (.int p.2))",
    "    (hatoms0 : AtomsSound (cutThreadEnv cuts L cid 0) M₀ x q 0 0 baseAtoms) :",
    "    let M := syncSummary.syncModel L cid M₀ cuts",
    "    let P := syncSummary.syncPlan L cid M₀ cuts",
    "    M.Exact P ∧ M.Enough P ∧ M.NoEarlyArrival P ∧ M.NoLapping P ∧ M.NoCircularWait P ∧ M.WellNumbered P :=",
    "  DlfSummary.conditionsHold_of_pipeBridge affSpec_checked bridge_checked hD0 htmaps hatoms0",
    "",
    s!"/-- Distinct ring-buffer stage regions `[s * {stageBytes}, (s + 1) * {stageBytes})` for `s < {S}`",
    "    are pairwise byte-disjoint modulo `2^32`. -/",
    s!"theorem ring_buffer_stages_disjoint (s₁ s₂ : Nat) (h₁ : s₁ < {S}) (h₂ : s₂ < {S}) (hne : s₁ ≠ s₂) :",
    s!"    DisjointMod 4294967296 ((s₁ * {stageBytes} : Nat) : ℤ) {stageBytes} ((s₂ * {stageBytes} : Nat) : ℤ) {stageBytes} :=",
    "  disjointMod_of_nonoverlap (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)",
    "",
    "/-- Master async pipeline DRF-SC theorem instantiating `PTXGraph.spokernel_ptx_drf_sc_end_to_end`",
    "    directly on the kernel's concrete `syncSummary.syncModel` & `syncSummary.syncPlan`. -/",
    "theorem drf_holds {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
    "    [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
    "    {L : Launch 𝕜} {cid : Dim3} {M₀ : Mem 𝕜} {cuts : CutVal} {x : ℤ} {q : Nat}",
    "    (hD0 : bridgeDom.Holds x q 0)",
    "    (htmaps : ∀ p ∈ tmapVals, cutThreadEnv cuts L cid 0 (.tmapBytes p.1) = some (.int p.2))",
    "    (hatoms0 : AtomsSound (cutThreadEnv cuts L cid 0) M₀ x q 0 0 baseAtoms)",
    "    {Ev Val : Type} [Fintype Ev] [DecidableEq Ev]",
    "    (G : PTXGraph Ev Val)",
    "    (hv : G.PTXValid)",
    "    (E : G.SyncModelEmbed (syncSummary.syncModel L cid M₀ cuts) (syncSummary.syncPlan L cid M₀ cuts))",
    "    (hsk : G.SpoKernelDRFCond) :",
    "    (∃ L_tr : List Ev, G.IsSCTrace L_tr ∧",
    "      ∀ L' : List Ev, G.IsSCTrace L' → ∀ b : ByteAddr, G.execTrace L' b = G.execTrace L_tr b) ∧",
    "    (∀ (r : Ev) (b : ByteAddr), G.isRead r → G.touches r b →",
    "      ((∀ w, G.isWrite w → G.touches w b → ¬ G.baseCausality w r) ∧",
    "        G.rf b none r ∧ G.valR r b = G.initMem b) ∨",
    "      (∃ w : Ev, G.IsLastWriteBefore b w r ∧ G.rf b (some w) r ∧ G.valR r b = G.valW w b)) :=",
    "  G.spokernel_ptx_drf_sc_end_to_end hv E (cta_sync_conditions hD0 htmaps hatoms0).2.2.2.2.1 hsk",
    "",
    "#print axioms cta_sync_conditions",
    "#print axioms ring_buffer_stages_disjoint",
    "#print axioms drf_holds",
    "",
    s!"end {nsPrefix}.DRF",
    ""
  ]
  some (String.intercalate "\n" lines)

end TensorLean.Cert
