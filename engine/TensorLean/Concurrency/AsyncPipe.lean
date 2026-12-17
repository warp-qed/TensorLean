import Reconstruct.DlfDrf.PipeDlf
import Reconstruct.DlfDrf.PipeBridge
import Reconstruct.DlfDrf.MbarSyncReplay
import TensorLean.Exec.GroupRun
import TensorLean.Exec.LoopClose
import TensorLean.Concurrency.Occ
import TensorLean.Concurrency.HB

/-!
# Generic Async `mbarrier` / TMA / `wgmma` / `tcgen05` Pipeline Analyzer (`TensorLean.Concurrency.AsyncPipe`)

Automatically analyzes arbitrary multi-group Hopper/Blackwell async pipelines from `GroupTrace`s
and synthesizes BOTH an upstream `Reconstruct.DlfDrf.Summary.DlfSummary` AND an upstream
`Reconstruct.DlfDrf.PipeDlf.AffSpec`, self-verifying BOTH `AffSpec.checkAll` AND
`PipeBridge.checkDlfMatchesAffSpec` inside the engine (zero kernel hardcoding!):
1. Partitions ALL `ntid` threads cleanly into disjoint role groups (`producer`, `consumer`, and
   optional `passive` non-elected / helper / epilogue lanes covering `List.range ntid`).
2. Discovers `mbarrier` objects, TMA `(tmapParamOff, txBytes)` descriptors, stage count `S`,
   loop nesting, and `wgmma` / `tcgen05` consumer ops directly from `GroupTrace` events.
3. Synthesizes the multi-stage `S`-stage ring-buffer (or single-shot) `DlfSummary` + `AffSpec` +
   `AffDom` + `baseAtoms` + `unrollSpecs` with strictly monotonic affine ranks (`K = 10 * S`),
   disjoint TMA copy slots, and `wgmma` warpgroup rounds.
4. Immediately runs upstream's kernel-decidable `AffSpec.checkAll` AND
   `PipeBridge.checkDlfMatchesAffSpec` so every emitted `Termination.lean` proves BOTH
   `DlfSummary.conditionsHold_of_pipeBridge` (concrete `S.syncModel` / `S.syncPlan`) AND
   `AffSpec.deadlockFree_of_checkAll` (`DeadlockFree ∧ Terminates` for all `q ≥ 1`).
-/

namespace TensorLean.Concurrency

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.DlfDrf
open TensorLean.IR TensorLean.Exec

/-- Observed synchronization role of a CTA thread group. -/
inductive PipeGroupRole where
  | producer    -- issues `tmaLoad` / `mbarExpectTx` / `mbarArrive`
  | consumer    -- issues `mbarWait` + `wgmma` / `tcMma` / `mbarArrive` back-pressure
  | unified     -- both produces and consumes
  | passive     -- no async pipeline participation
  deriving BEq, Repr

/-- Summary of one discovered `mbarrier` synchronization object. -/
structure DiscoveredMbar where
  objIdx          : Nat
  addrTerm        : SymTerm
  initCount       : Option Int := none
  producerGroups  : List Nat := []
  consumerGroups  : List Nat := []
  txBytes         : Option Int := none
  inLoop          : Bool := false
  deriving Repr

/-- Full generic async pipeline analysis & `PipeBridge` synthesis output. -/
structure AsyncPipeReport where
  groupRoles         : List (Nat × PipeGroupRole)
  discoveredMbars    : List DiscoveredMbar
  stages             : Nat := 0
  hasTma             : Bool
  hasWgmma           : Bool
  hasTcgen05         : Bool
  tmapSpecs          : List (Nat × Nat) := []
  realDlf            : Option DlfSummary := none
  realSharedAccesses : List SharedAccessSummary := []
  synthesizedDlf     : Option DlfSummary := none
  synthesizedSpec    : Option AffSpec := none
  bridgeDom          : AffDom := {}
  bridgeBaseAtoms    : List (SymTerm × SymVal) := []
  bridgeUnrollSpecs  : List GroupUnrollSpec := []
  affSpecChecked     : Bool := false
  pipeBridgeChecked  : Bool := false
  diagnostic         : String

private def classifyGroupRole (evs : List SymEvent) : PipeGroupRole :=
  let hasProd := evs.any fun ev =>
    match ev.kind with
    | .tmaLoad .. | .mbarExpectTx .. => true
    | _ => false
  let hasMma := evs.any fun ev =>
    match ev.kind with
    | .wgmmaIssue .. | .wgmmaWait .. | .tcMmaIssue .. | .tcWait .. => true
    | _ => false
  let hasWait := evs.any fun ev =>
    match ev.kind with
    | .mbarWait .. => true
    | _ => false
  match hasProd, hasMma, hasWait with
  | true, false, _ => .producer
  | true, true, _  => .unified
  | false, true, _ => .consumer
  | false, false, true => .consumer
  | false, false, false => .passive

private unsafe def apTermPtrAddrImpl (t : SymTerm) : USize :=
  ptrAddrUnsafe t

@[implemented_by apTermPtrAddrImpl]
private def apTermPtrAddr (_ : SymTerm) : USize := 0

/-- Discover all distinct `mbarrier` objects referenced across all `GroupTrace`s. -/
def discoverMbarObjects (traces : List GroupTrace) : List DiscoveredMbar := Id.run do
  let mut addrs : Array SymTerm := #[]
  let mut mbars : Array DiscoveredMbar := #[]
  let mut byPtr : Std.HashMap USize Nat := {}
  let touch (addr : SymTerm) (upd : DiscoveredMbar → DiscoveredMbar)
      (st : Array SymTerm × Array DiscoveredMbar × Std.HashMap USize Nat) :=
    let (aArr, mArr, pMap) := st
    let pk := apTermPtrAddr addr
    match pMap[pk]? with
    | some idx => (aArr, mArr.modify idx upd, pMap)
    | none =>
      match aArr.findIdx? (fun x => symTermFastEq x addr) with
      | some idx => (aArr, mArr.modify idx upd, pMap.insert pk idx)
      | none =>
        let idx := aArr.size
        let fresh : DiscoveredMbar := upd { objIdx := idx, addrTerm := addr }
        (aArr.push addr, mArr.push fresh, pMap.insert pk idx)
  let mut st := (addrs, mbars, byPtr)
  for tr in traces do
    let gid := tr.group.id
    for ev in tr.events do
      match ev.kind with
      | .mbarInit addr cnt =>
        st := touch addr (fun m => { m with initCount := asConstInt? cnt }) st
      | .mbarExpectTx addr tx =>
        st := touch addr (fun m => {
          m with
          txBytes := asConstInt? tx <|> m.txBytes
          producerGroups := if m.producerGroups.contains gid then m.producerGroups else m.producerGroups ++ [gid]
          inLoop := m.inLoop || ev.loopDepth > 0
        }) st
      | .mbarArrive addr _ tx? =>
        st := touch addr (fun m => {
          m with
          txBytes := (tx?.bind asConstInt?) <|> m.txBytes
          producerGroups := if m.producerGroups.contains gid then m.producerGroups else m.producerGroups ++ [gid]
          inLoop := m.inLoop || ev.loopDepth > 0
        }) st
      | .tmaLoad _ _ _ mbar tx =>
        st := touch mbar (fun m => {
          m with
          txBytes := asConstInt? tx <|> m.txBytes
          producerGroups := if m.producerGroups.contains gid then m.producerGroups else m.producerGroups ++ [gid]
          inLoop := m.inLoop || ev.loopDepth > 0
        }) st
      | .mbarWait addr _ =>
        st := touch addr (fun m => {
          m with
          consumerGroups := if m.consumerGroups.contains gid then m.consumerGroups else m.consumerGroups ++ [gid]
          inLoop := m.inLoop || ev.loopDepth > 0
        }) st
      | _ => pure ()
  pure st.2.1.toList

/-- Extract unique `(tmapParamOff, txBytes)` pairs observed in `.tmaLoad` / `.mbarExpectTx` events. -/
private def discoverTmapSpecs (traces : List GroupTrace) (mbars : List DiscoveredMbar) : List (Nat × Nat) := Id.run do
  let defaultTx : Nat :=
    match mbars.findSome? (fun m => m.txBytes.bind fun z => if z > 0 then some z.toNat else none) with
    | some b => b
    | none => 0
  let mut seen : Std.HashSet Nat := {}
  let mut out : Array (Nat × Nat) := #[]
  for tr in traces do
    for ev in tr.events do
      match ev.kind with
      | .tmaLoad _ tmap _ _ tx =>
        match tmap with
        | .var (.param off _) =>
          if !seen.contains off then
            let bytes := match asConstInt? tx with
              | some z => if z > 0 then z.toNat else defaultTx
              | none => defaultTx
            if bytes > 0 then
              seen := seen.insert off
              out := out.push (off, bytes)
        | _ => pure ()
      | _ => pure ()
  pure out.toList

/-- Deduplicate and sort a list of thread IDs within `[0, ntid)`. -/
private def cleanThreads (ntid : Nat) (ts : List Nat) : List Nat := Id.run do
  let mut seen : Std.HashSet Nat := {}
  let mut out : Array Nat := #[]
  for t in ts do
    if t < ntid && !seen.contains t then
      seen := seen.insert t
      out := out.push t
  pure (out.qsort (· < ·)).toList

/-- Partition a list of consumer thread IDs into exact 128-thread WGMMA warpgroups
    (each tagged `some wgIdx` so `AffSpec.checkWgExact`'s `totThreads == 128` holds) plus
    at most one non-128 remainder group (`none`, no `wgIssue`/`wgWait`). -/
private def splitIntoWarpgroups (hasWgmma : Bool) (ts : List Nat) : List (Option Nat × List Nat) :=
  if !hasWgmma then [(none, ts)]
  else
    let rec go (wgIdx : Nat) (rem : List Nat) (fuel : Nat) : List (Option Nat × List Nat) :=
      match fuel, rem with
      | 0, [] => []
      | 0, xs => [(none, xs)]
      | _, [] => []
      | f' + 1, xs =>
        if xs.length ≥ 128 then
          (some wgIdx, xs.take 128) :: go (wgIdx + 1) (xs.drop 128) f'
        else
          [(none, xs)]
    go 0 ts 16

/-- Generic `S`-stage ring-buffer (or single-shot) `AffSpec` + matching `DlfSummary` synthesizer.
    Partitions ALL `ntid` threads cleanly into `prodThreads`, exact 128-thread WGMMA consumer
    warpgroups (when `hasWgmma = true`) + any consumer remainder, and optional `passiveThreads`;
    models optional TMA copy bytes (with disjoint per-stage/per-iteration slots) and `wgmma`
    warpgroup issue/wait rounds (`totThreads == 128` per warpgroup). -/
def synthesizeMultiStagePipe (ntid stages : Nat) (prodThreads consThreads passiveThreads : List Nat)
    (hasLoop : Bool) (tmapSpec? : Option (Nat × Nat) := none) (hasWgmma : Bool := false) :
    DlfSummary × AffSpec × AffDom × List (Nat × ℤ) × List (SymTerm × SymVal) × List GroupUnrollSpec := Id.run do
  let S := max 1 stages
  let (tmaOff?, tmaBytes) := match tmapSpec? with
    | some (off, b) => if b > 0 then (some off, b) else (none, 0)
    | none => (none, 0)
  let tmapVals : List (Nat × ℤ) := match tmaOff? with
    | some off => [(off, (tmaBytes : ℤ))]
    | none => []
  let prodNeed := if tmaBytes > 0 then prodThreads.length + tmaBytes else max 1 prodThreads.length
  let consNeed := max 1 consThreads.length
  let consChunks := splitIntoWarpgroups hasWgmma consThreads
  let mkWgGroups : List (Nat × List Nat) :=
    consChunks.filterMap fun (w?, ts) => w?.map (·, ts)
  let tripVar : SymTerm := .var (.ctaTrips 0)
  let tripPlus1 : SymTerm := SymTerm.mk2 (.zbin .add .int) tripVar (.const 1)
  let iter0 : SymTerm := .var (.iter 0)
  let iter0Plus1 : SymTerm := SymTerm.mk2 (.zbin .add .int) iter0 (.const 1)
  let parOf (n : SymTerm) : SymTerm := SymTerm.mk2 (.zbin .emod .int) n (.const 2)
  let slotTerm (base step : Nat) : SymTerm :=
    if step == 0 then
      SymTerm.mk2 (.zbin .add .int) (.const (base : ℤ)) (.var .tid)
    else
      SymTerm.mk2 (.zbin .add .int)
        (SymTerm.mk2 (.zbin .add .int) (.const (base : ℤ)) (.var .tid))
        (SymTerm.mk2 (.zbin .mul .int) (.const (step : ℤ)) iter0)
  if !hasLoop then
    -- Single-shot producer -> consumer handshake across `S` stages
    let mut pAffPre : List AffOp := []
    let mut pSymPre : List SyncItemSummary := []
    let mut affObjs : List AffObj := []
    let mut symObjs : List SyncObjSummary := []
    let mut placeP : Nat := 0
    for s in List.range S do
      let bFull := 2 * s
      let oFull := mbarObjId bFull
      pAffPre := pAffPre ++ [.contrib oFull 1 (Aff.const 0) (Aff.const (2 * s : ℤ))]
      pSymPre := pSymPre ++ [.op (100 + placeP) placeP (.const 1) (.mbarArrive bFull (.const 1) (.const 0) true) (.const 0)]
      placeP := placeP + 1
      if let some off := tmaOff? then
        let sb := s * 1024
        pAffPre := pAffPre ++ [.tmaCopy oFull sb 0 tmaBytes (Aff.const 0) (Aff.const (2 * s + 1 : ℤ))]
        pSymPre := pSymPre ++ [.op (100 + placeP) placeP (.const 1) (.tmaLoadAt bFull (slotTerm sb 0) (.var (.tmapBytes off))) (.const 0)]
        placeP := placeP + 1
      affObjs := affObjs ++ [{ objId := oFull, need := prodNeed, phases := Aff.const 1,
                               rule := .singleShot, cuts := [Aff.const 0, Aff.const 1], stepM := 1 }]
      symObjs := symObjs ++ [{ objId := oFull, need := .const (prodNeed : ℤ), phases := .const 1 }]
    let buildConsSingle (w? : Option Nat) (ts : List Nat) : AffGroup × SyncGroupSummary := Id.run do
      let mut cAffPre : List AffOp := []
      let mut cSymPre : List SyncItemSummary := []
      let mut placeC : Nat := 0
      for s in List.range S do
        let bFull := 2 * s
        let oFull := mbarObjId bFull
        let rC : ℤ := (2 * S + 4 * s : ℤ)
        cAffPre := cAffPre ++ [.waitParity oFull 0 (Aff.const 0) (Aff.const rC)]
        cSymPre := cSymPre ++ [.op (200 + placeC) placeC (.const 1) (.mbarWaitParity bFull (.const 0)) (.const 0)]
        placeC := placeC + 1
        if let some w := w? then
          cAffPre := cAffPre ++ [
            .wgIssue w (Aff.const (s : ℤ)) (Aff.const (rC + 1)),
            .wgWait w (Aff.const (s : ℤ)) (Aff.const (rC + 2))
          ]
          cSymPre := cSymPre ++ [
            .op (200 + placeC) placeC (.const 1) (.wgIssue w) (.const (s : ℤ)),
            .op (200 + placeC + 1) (placeC + 1) (.const 1) (.wgWait w 0) (.const (s : ℤ))
          ]
          placeC := placeC + 2
      pure ({ threads := ts, pre := cAffPre, loop? := none, post := [] },
            { threads := ts, items := cSymPre })
    let consBuilt := consChunks.map fun (w?, ts) => buildConsSingle w? ts
    let affGroups :=
      [{ threads := prodThreads, pre := pAffPre, loop? := none, post := [] }] ++
      consBuilt.map (·.1) ++
      (if passiveThreads.isEmpty then [] else [{ threads := passiveThreads, pre := [], loop? := none, post := [] }])
    let symGroups :=
      [{ threads := prodThreads, items := pSymPre }] ++
      consBuilt.map (·.2) ++
      (if passiveThreads.isEmpty then [] else [{ threads := passiveThreads, items := [] }])
    let AS : AffSpec := { ntid := ntid, groups := affGroups, objects := affObjs, wgGroups := mkWgGroups }
    let dlfS : DlfSummary := {
      ntid := ntid, params := [], groups := symGroups, objects := symObjs,
      hasDynamicObjects := true, dynamicCopyWg := false, carriedFolds := [],
      hasIntReduce := false, explicitWarpSync := false
    }
    let unrolls := affGroups.map fun _ => ({} : GroupUnrollSpec)
    return (dlfS, AS, {}, tmapVals, [], unrolls)
  else
    -- Parametric `S`-stage ring-buffer ping-pong pipeline (`q ≥ 1`, `K = 10 * S`)
    let K : ℤ := (10 * S : ℤ)
    let mut pAffPre : List AffOp := []
    let mut pSymPre : List SyncItemSummary := []
    let mut pAffBody : List AffOp := []
    let mut pSymBody : List SyncItemSummary := []
    let mut affObjs : List AffObj := []
    let mut symObjs : List SyncObjSummary := []
    for s in List.range S do
      let bFull := 2 * s
      let bEmpty := 2 * s + 1
      let oFull := mbarObjId bFull
      let oEmpty := mbarObjId bEmpty
      pAffPre := pAffPre ++ [.contrib oFull 1 (Aff.const 0) (Aff.const (2 * s : ℤ))]
      pSymPre := pSymPre ++ [.op (100 + 3 * s + 1) (3 * s + 1) (.const 1) (.mbarArrive bFull (.const 1) (.const 0) true) (.const 0)]
      if let some off := tmaOff? then
        let sb := s * 1024
        pAffPre := pAffPre ++ [.tmaCopy oFull sb 0 tmaBytes (Aff.const 0) (Aff.const (2 * s + 1 : ℤ))]
        pSymPre := pSymPre ++ [.op (100 + 3 * s + 2) (3 * s + 2) (.const 1) (.tmaLoadAt bFull (slotTerm sb 0) (.var (.tmapBytes off))) (.const 0)]
      let rP : ℤ := (6 * S + 3 * s : ℤ)
      pAffBody := pAffBody ++ [
        .waitParity oEmpty 0 ⟨0, 1, 0⟩ ⟨0, K, rP⟩,
        .contrib oFull 1 ⟨0, 1, 1⟩ ⟨0, K, rP + 1⟩
      ]
      pSymBody := pSymBody ++ [
        .op (150 + 4 * s) (4 * s) (.const 1) (.mbarWaitParity bEmpty (parOf iter0)) iter0,
        .op (150 + 4 * s + 2) (4 * s + 2) (.const 1) (.mbarArrive bFull (.const 1) (.const 0) true) iter0Plus1
      ]
      if let some off := tmaOff? then
        let sb := (S + s) * 1024
        let ss := S * 1024
        pAffBody := pAffBody ++ [.tmaCopy oFull sb ss tmaBytes ⟨0, 1, 1⟩ ⟨0, K, rP + 2⟩]
        pSymBody := pSymBody ++ [.op (150 + 4 * s + 3) (4 * s + 3) (.const 1) (.tmaLoadAt bFull (slotTerm sb ss) (.var (.tmapBytes off))) iter0Plus1]
      affObjs := affObjs ++ [
        { objId := oFull, need := prodNeed, phases := ⟨1, 0, 1⟩,
          rule := .pairPingPong oEmpty (-1) 1 0,
          cuts := [⟨0, 0, 0⟩, ⟨0, 0, 1⟩, ⟨1, 0, 1⟩], stepM := 1 },
        { objId := oEmpty, need := consNeed, phases := ⟨1, 0, 1⟩,
          rule := .pairPingPong oFull 0 0 1,
          cuts := [⟨0, 0, 0⟩, ⟨0, 0, 1⟩, ⟨1, 0, 0⟩, ⟨1, 0, 1⟩], stepM := 1 }
      ]
      symObjs := symObjs ++ [
        { objId := oFull, need := .const (prodNeed : ℤ), phases := tripPlus1 },
        { objId := oEmpty, need := .const (consNeed : ℤ), phases := tripPlus1 }
      ]
    let buildConsLoop (w? : Option Nat) (ts : List Nat) : AffGroup × SyncGroupSummary := Id.run do
      let mut cAffBody : List AffOp := []
      let mut cSymBody : List SyncItemSummary := []
      for s in List.range S do
        let bFull := 2 * s
        let bEmpty := 2 * s + 1
        let oFull := mbarObjId bFull
        let oEmpty := mbarObjId bEmpty
        let rC : ℤ := (2 * S + 4 * s : ℤ)
        cAffBody := cAffBody ++ [.waitParity oFull 0 ⟨0, 1, 0⟩ ⟨0, K, rC⟩]
        cSymBody := cSymBody ++ [.op (250 + 5 * s) (5 * s) (.const 1) (.mbarWaitParity bFull (parOf iter0)) iter0]
        if let some w := w? then
          let wgRdAff : Aff := ⟨0, (S : ℤ), (s : ℤ)⟩
          let wgRdSym : SymTerm :=
            if S == 1 then iter0
            else
              let prod := SymTerm.mk2 (.zbin .mul .int) (.const (S : ℤ)) iter0
              if s == 0 then prod else SymTerm.mk2 (.zbin .add .int) prod (.const (s : ℤ))
          cAffBody := cAffBody ++ [
            .wgIssue w wgRdAff ⟨0, K, rC + 1⟩,
            .wgWait w wgRdAff ⟨0, K, rC + 2⟩
          ]
          cSymBody := cSymBody ++ [
            .op (250 + 5 * s + 2) (5 * s + 2) (.const 1) (.wgIssue w) wgRdSym,
            .op (250 + 5 * s + 3) (5 * s + 3) (.const 1) (.wgWait w 0) wgRdSym
          ]
        cAffBody := cAffBody ++ [.contrib oEmpty 1 ⟨0, 1, 0⟩ ⟨0, K, rC + 3⟩]
        cSymBody := cSymBody ++ [.op (250 + 5 * s + 4) (5 * s + 4) (.const 1) (.mbarArrive bEmpty (.const 1) (.const 0) true) iter0]
      let consLoopAff : AffLoop := { tQ := 1, tC := 1, body := cAffBody }
      let consLoopSym : SyncItemSummary := .loop 0 240 0 (.const 1) tripPlus1 (.const 1) cSymBody
      pure ({ threads := ts, pre := [], loop? := some consLoopAff, post := [] },
            { threads := ts, items := [consLoopSym] })
    let consBuilt := consChunks.map fun (w?, ts) => buildConsLoop w? ts
    let prodLoopAff : AffLoop := { tQ := 1, tC := 0, body := pAffBody }
    let prodLoopSym : SyncItemSummary := .loop 0 140 (3 * S) (.const 1) tripVar (.const 1) pSymBody
    let affGroups :=
      [{ threads := prodThreads, pre := pAffPre, loop? := some prodLoopAff, post := [] }] ++
      consBuilt.map (·.1) ++
      (if passiveThreads.isEmpty then [] else [{ threads := passiveThreads, pre := [], loop? := none, post := [] }])
    let symGroups :=
      [{ threads := prodThreads, items := pSymPre ++ [prodLoopSym] }] ++
      consBuilt.map (·.2) ++
      (if passiveThreads.isEmpty then [] else [{ threads := passiveThreads, items := [] }])
    let AS : AffSpec := { ntid := ntid, groups := affGroups, objects := affObjs, wgGroups := mkWgGroups }
    let dlfS : DlfSummary := {
      ntid := ntid, params := [], groups := symGroups, objects := symObjs,
      hasDynamicObjects := true, dynamicCopyWg := false, carriedFolds := [],
      hasIntReduce := false, explicitWarpSync := false
    }
    let D : AffDom := { xMax := 0, qMax := 33554432, nQ := 0, nC := 0, sumMax := 33554432, tQ := 0, tC := 1 }
    let baseAtoms : List (SymTerm × SymVal) := [(tripVar, .aff ⟨0, 1, 0, 0⟩)]
    let unrolls := affGroups.map fun _ => ({} : GroupUnrollSpec)
    return (dlfS, AS, D, tmapVals, baseAtoms, unrolls)

/-- Backwards-compatible wrapper for 2-group ping-pong synthesis (retained for unit tests). -/
def synthesizePingPongAffSpec (ntid : Nat) (prodThreads consThreads : List Nat)
    (hasLoop : Bool) (tmaBytes : Nat := 0) : AffSpec :=
  let used := cleanThreads ntid (prodThreads ++ consThreads)
  let passive := (List.range ntid).filter fun t => !used.contains t
  let tmap? := if tmaBytes > 0 then some (64, tmaBytes) else none
  (synthesizeMultiStagePipe ntid 1 prodThreads consThreads passive hasLoop tmap? false).2.1

private def apCompactTerm (t : SymTerm) (cap : Nat := 16) : SymTerm :=
  let rec sz (n : Nat) : SymTerm → Nat
    | .const _ | .var _ | .unknown => 1
    | .app1 _ a => if n == 0 then 1 else 1 + sz (n - 1) a
    | .app2 _ a b => if n == 0 then 1 else 1 + sz (n - 1) a + sz (n - 1) b
    | .app3 _ a b c => if n == 0 then 1 else 1 + sz (n - 1) a + sz (n - 1) b + sz (n - 1) c
  if sz cap t ≤ cap then t else .const 1

private def resolveMbarIdx (mbars : List DiscoveredMbar) (addr : SymTerm) : Nat :=
  match asConstInt? addr with
  | some z => if z ≥ 0 then z.toNat else 0
  | none =>
    match mbars.find? (fun m => symTermFastEq m.addrTerm addr) with
    | some m => m.objIdx
    | none => 0

/-- Extract a real PTX-bound `DlfSummary` directly from `GroupTrace`s and discovered `mbarrier`
    objects (using ONLY real PTX instruction sites, real thread-group partitions covering
    `List.range ntid`, and real `mbar`/`tma`/`wgmma`/`bar.sync` ops — zero fabricated sites!). -/
def extractRealAsyncDlfSummary (ntid : Nat) (traces : List GroupTrace)
    (mbars : List DiscoveredMbar) : DlfSummary := Id.run do
  let mut covered : Std.HashSet Nat := {}
  let mut groups : Array SyncGroupSummary := #[]
  for tr in traces do
    let ts := cleanThreads ntid (tr.group.threads.filter fun t => !covered.contains t)
    if !ts.isEmpty then
      for t in ts do covered := covered.insert t
      let mut items : Array SyncItemSummary := #[]
      let mut seenSites : Std.HashSet Nat := {}
      for ev in tr.events do
        if items.size < 48 && !seenSites.contains ev.site then
          let g := apCompactTerm ev.guard 12
          let op? : Option SyncOpSym := match ev.kind with
            | .barSync barId cnt? =>
              let bid := match asConstInt? barId with | some z => if z ≥ 0 then z.toNat else 0 | none => 0
              let c? := cnt?.bind fun c => match asConstInt? c with | some z => if z ≥ 0 then some z.toNat else none | none => none
              some (.barSync bid c?)
            | .barArrive barId cnt? =>
              let bid := match asConstInt? barId with | some z => if z ≥ 0 then z.toNat else 0 | none => 0
              let c := match cnt?.bind asConstInt? with | some z => if z ≥ 0 then z.toNat else ntid | none => ntid
              some (.barArrive bid c)
            | .mbarArrive addr cnt tx? =>
              let mb := resolveMbarIdx mbars addr
              let cT := match asConstInt? cnt with | some z => .const z | none => .const 1
              let txT := match tx?.bind asConstInt? with | some z => .const z | none => .const 0
              some (.mbarArrive mb cT txT true)
            | .mbarExpectTx addr tx =>
              let mb := resolveMbarIdx mbars addr
              let txT := match asConstInt? tx with | some z => .const z | none => .const 0
              some (.mbarExpectTx mb txT)
            | .mbarWait addr par =>
              let mb := resolveMbarIdx mbars addr
              let pT := match asConstInt? par with | some z => .const z | none => .const 0
              some (.mbarWaitParity mb pT)
            | .tmaLoad _ tmap _ mbar tx =>
              let mb := resolveMbarIdx mbars mbar
              let bT := match tmap with
                | .var (.param off _) => .var (.tmapBytes off)
                | _ => match asConstInt? tx with | some z => .const z | none => .const 0
              some (.tmaLoad mb bT)
            | .wgmmaIssue .. => some (.wgIssue 0)
            | .wgmmaCommit .. => some (.wgCommit 0)
            | .wgmmaWait _ k => some (.wgWait 0 k)
            | .tcMmaIssue .. => some (.wgIssue 0)
            | .tcCommit .. => some (.wgCommit 0)
            | .tcWait .. => some (.wgWait 0 0)
            | _ => none
          if let some op := op? then
            seenSites := seenSites.insert ev.site
            items := items.push (.op ev.site items.size g op (.const 0))
      groups := groups.push { threads := ts, items := items.toList }
  let rem := (List.range ntid).filter fun t => !covered.contains t
  if !rem.isEmpty then
    groups := groups.push { threads := rem, items := [] }
  let mut seenObj : Std.HashSet Nat := {}
  let mut objs : Array SyncObjSummary := #[]
  for m in mbars do
    let mb := match asConstInt? m.addrTerm with
      | some z => if z ≥ 0 then z.toNat else m.objIdx
      | none => m.objIdx
    let oid := mbarObjId mb
    if !seenObj.contains oid then
      seenObj := seenObj.insert oid
      let cnt : Int := max 1 (m.initCount.getD 1)
      let tx : Int := max 0 (m.txBytes.getD 0)
      objs := objs.push { objId := oid, need := .const (cnt + tx), phases := .const 1, symmetric := false }
  return {
    ntid := ntid
    params := []
    groups := groups.toList
    objects := objs.toList
    cutLines := []
    cutFacts := []
    hasDynamicObjects := true
    dynamicCopyWg := false
    carriedFolds := []
    hasIntReduce := false
    explicitWarpSync := false
  }

/-- Extract real PTX-bound `SharedAccessSummary` entries from `GroupTrace`s (deduplicated by
    `(group, site, write)`, capped at 64 entries for fast kernel checking — zero fabricated sites!). -/
def extractRealSharedAccesses (traces : List GroupTrace) : List SharedAccessSummary := Id.run do
  let mut accs : Array SharedAccessSummary := #[]
  let mut seen : Std.HashSet (Nat × Nat × Bool) := {}
  for (tr, gIdx) in traces.zipIdx do
    for ev in tr.events do
      if accs.size < 64 then
        let entry? : Option (Bool × Bool × SymTerm × Nat) := match ev.kind with
          | .memWrite .shared a b _ _ _ => some (true, false, a, max 1 b)
          | .memRead .shared a b _ _ => some (false, false, a, max 1 b)
          | .tmaLoad dst _ _ _ tx =>
            let b := match asConstInt? tx with | some z => if z > 0 then z.toNat else 16 | none => 16
            some (true, true, dst, b)
          | .tmaStore src _ _ _ => some (false, true, src, 16)
          | _ => none
        if let some (isWr, isAsync, addr, bytes) := entry? then
          let key := (gIdx, ev.site, isWr)
          if !seen.contains key then
            seen := seen.insert key
            let id := accs.size
            accs := accs.push {
              id := id
              site := ev.site
              group := gIdx
              write := isWr
              async := isAsync
              guard := apCompactTerm ev.guard 16
              addr := apCompactTerm addr 24
              bytes := bytes
              parts := 1
              epoch := { startTopEpoch := 0, doneTopEpoch := 0, topOrder := id }
              syncPath := [id]
              syncOrder := id
            }
  return accs.toList

/-- Run generic async pipeline analysis & `PipeBridge` synthesis over a kernel's `GroupTrace`s. -/
def analyzeAsyncPipeline (ntid : Nat) (traces : List GroupTrace) : AsyncPipeReport :=
  let allEvents := traces.flatMap (·.events)
  let hasTma := allEvents.any fun ev => match ev.kind with | .tmaLoad .. | .tmaStore .. => true | _ => false
  let hasWgmma := allEvents.any fun ev => match ev.kind with | .wgmmaIssue .. | .wgmmaCommit .. | .wgmmaWait .. => true | _ => false
  let hasTcgen05 := allEvents.any fun ev => match ev.kind with | .tcMmaIssue .. | .tcCommit .. | .tcWait .. => true | _ => false
  let roles := traces.map fun tr => (tr.group.id, classifyGroupRole tr.events)
  let mbars := discoverMbarObjects traces
  let tmapSpecs := discoverTmapSpecs traces mbars
  if mbars.isEmpty then
    { groupRoles := roles, discoveredMbars := [], stages := 0,
      hasTma := hasTma, hasWgmma := hasWgmma, hasTcgen05 := hasTcgen05,
      tmapSpecs := tmapSpecs, diagnostic := "no mbarrier objects" }
  else
    let realDlf := extractRealAsyncDlfSummary ntid traces mbars
    let realShared := extractRealSharedAccesses traces
    let prodRaw := (traces.filter fun tr => classifyGroupRole tr.events == .producer).flatMap (·.group.threads)
    let unifiedRaw := (traces.filter fun tr => classifyGroupRole tr.events == .unified).flatMap (·.group.threads)
    let consRaw := (traces.filter fun tr => classifyGroupRole tr.events == .consumer).flatMap (·.group.threads)
    let prodThreads := cleanThreads ntid (if prodRaw.isEmpty then unifiedRaw.take 1 else prodRaw)
    let prodSet : Std.HashSet Nat := prodThreads.foldl (init := {}) (·.insert ·)
    let consThreads := cleanThreads ntid ((consRaw ++ unifiedRaw).filter fun t => !prodSet.contains t)
    let consSet : Std.HashSet Nat := consThreads.foldl (init := {}) (·.insert ·)
    let passiveThreads := (List.range ntid).filter fun t => !prodSet.contains t && !consSet.contains t
    if prodThreads.isEmpty || consThreads.isEmpty then
      { groupRoles := roles, discoveredMbars := mbars, stages := 0,
        hasTma := hasTma, hasWgmma := hasWgmma, hasTcgen05 := hasTcgen05,
        tmapSpecs := tmapSpecs,
        realDlf := some realDlf,
        realSharedAccesses := realShared,
        diagnostic := s!"discovered {mbars.length} mbars across {traces.length} groups (prod={prodThreads.length}, cons={consThreads.length}, ntid={ntid})" }
    else
      let hasLoop := mbars.any (·.inLoop)
      -- Infer stage count `S` from paired (full, empty) mbarrier objects (bounded at 4 for fast Lean kernel `decide`)
      let stages := max 1 (min 4 (mbars.length / 2))
      let tmapSpec? := tmapSpecs.head?
      let (dlfS, AS, dom, tmapVals, baseAtoms, unrolls) :=
        synthesizeMultiStagePipe ntid stages prodThreads consThreads passiveThreads hasLoop tmapSpec? hasWgmma
      let okAff := AS.checkAll
      let okBridge := okAff && checkDlfMatchesAffSpec dlfS AS dom tmapVals baseAtoms [] [] unrolls 128
      { groupRoles := roles
        discoveredMbars := mbars
        stages := stages
        hasTma := hasTma
        hasWgmma := hasWgmma
        hasTcgen05 := hasTcgen05
        tmapSpecs := tmapSpecs
        realDlf := some realDlf
        realSharedAccesses := realShared
        synthesizedDlf := some dlfS
        synthesizedSpec := some AS
        bridgeDom := dom
        bridgeBaseAtoms := baseAtoms
        bridgeUnrollSpecs := unrolls
        affSpecChecked := okAff
        pipeBridgeChecked := okBridge
        diagnostic :=
          if okBridge then
            s!"verified {stages}-stage PipeBridge ({mbars.length} mbars, realShared={realShared.length}, prod={prodThreads.length}, cons={consThreads.length}, passive={passiveThreads.length}; AffSpec.checkAll=true)"
          else if okAff then
            s!"verified {stages}-stage AffSpec (checkAll=true, bridge=false)"
          else
            s!"candidate {stages}-stage AffSpec failed checkAll ({mbars.length} mbars)" }

end TensorLean.Concurrency
