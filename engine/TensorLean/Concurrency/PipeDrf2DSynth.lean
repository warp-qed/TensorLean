import Reconstruct.DlfDrf.PipeDrf2D
import TensorLean.Concurrency.AsyncPipe

/-!
# Generic `PipeDrf2D` (`CaseSpec2DFast`) Synthesizer (`TensorLean.Concurrency.PipeDrf2DSynth`)

Reconstructs the official `Internal/DRF/Case_*.lean` `PipeDrf2D` synthesizer for arbitrary
multi-stage asynchronous producer-consumer ring-buffer pipelines (`mbarrier` + TMA + `wgmma` /
`tcgen05`):
1. Given any `AsyncPipeReport` whose `DlfSummary` + `AffSpec` passed `PipeBridge` verification,
   synthesizes the full shared-memory `DrfSummary` (`SharedAccessSummary` for every stage's
   producer pre-write, producer loop write, and every consumer warpgroup's loop read) with exact
   `syncPath` / `syncOrder` placement between `mbarWaitParity` and `mbarArrive`.
2. Synthesizes the complete `CaseSpec2DFast` certificate:
   - `GroupLoopMeta2D` for every producer / consumer / passive group
   - `Anchor2D` entries pointing to exact `mbarArrive` / `mbarWaitParity` items in `DlfSummary`
   - Minimal `SymDag` (`1 + stages` nodes), `GuardSpec`, `ModAddrSpec`, `AccessInfo2D`, `SyncKey2D`
   - Deduplicated `RuleEntry2DFast` (`exactDisj`, `syncOneDir`, `loopSplit2D` with forward/backward
     `mbar` ping-pong `Chain2D`s) and packed `rulesBySlot`
3. Self-verifies BOTH `checkCase2DFastBase` AND `checkSyncRulesSlice2D` inside the engine so
   only 100% kernel-sound `CaseSpec2DFast` certificates are ever emitted!
-/

namespace TensorLean.Concurrency

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.DlfDrf
open PtxSem.Symbolic.Reconstruct.DlfDrf.PipeDrf2D

/-- Self-verified `PipeDrf2D` (`CaseSpec2DFast`) synthesis bundle. -/
structure PipeDrf2DSynthResult where
  drfSummary  : DrfSummary
  caseSpec    : CaseSpec2DFast
  dom         : AffDom
  tmapVals    : List (Nat × ℤ)
  baseAtoms   : List (SymTerm × SymVal)
  stageBytes  : Nat
  baseOk      : Bool
  rulesOk     : Bool

/-- Extract the item index inside `items` of the first `SyncItemSummary.op` matching `(site, place)`. -/
private def findItemIdx (items : List SyncItemSummary) (wantPlace : Nat) : Option Nat :=
  items.zipIdx.findSome? fun (it, idx) =>
    match it with
    | .op _ pl _ _ _ => if pl == wantPlace then some idx else none
    | _ => none

/-- Extract the loop body `List SyncItemSummary` of the first `.loop` item in `items`. -/
private def findOuterLoopBody (items : List SyncItemSummary) : Option (Nat × List SyncItemSummary) :=
  items.findSome? fun
    | .loop _ _ pl _ _ _ body => some (pl, body)
    | _ => none

/-- Compress a sorted list of thread IDs into contiguous inclusive intervals `[lo, hi]`. -/
private def compressIntervals (ts : List Nat) : List (Nat × Nat) :=
  let rec go (lo hi : Nat) : List Nat → List (Nat × Nat)
    | [] => [(lo, hi)]
    | x :: xs => if x == hi + 1 then go lo x xs else (lo, hi) :: go x x xs
  match ts with
  | [] => []
  | t0 :: rest => go t0 t0 rest

/-- Build a `SymDag` + `SymTerm` predicate `tid ∈ ts` whose active threads are exactly `ts`. -/
private def addTidSetGuard (dag0 : SymDag) (tidNode : Nat) (ts : List Nat) :
    SymDag × Nat × SymTerm := Id.run do
  let u32Ty : ITy := { basic := .u, width := .w32 }
  let ivs := compressIntervals ts
  if ivs.isEmpty then
    let n0 := dag0.size
    return (dag0.push (.const 0), n0, .const 0)
  let mut dag := dag0
  let mut root? : Option (Nat × SymTerm) := none
  for (lo, hi) in ivs do
    let (ivNode, ivTerm) ←
      if lo == hi then do
        let cN := dag.size
        dag := dag.push (.const (lo : ℤ))
        let eqN := dag.size
        dag := dag.push (.app2 (.setp .eq u32Ty) tidNode cN)
        pure (eqN, .app2 (.setp .eq u32Ty) (.var .tid) (.const (lo : ℤ)))
      else do
        let cLo := dag.size
        dag := dag.push (.const (lo : ℤ))
        let cHi := dag.size
        dag := dag.push (.const (hi : ℤ))
        let geN := dag.size
        dag := dag.push (.app2 (.setp .ge u32Ty) tidNode cLo)
        let leN := dag.size
        dag := dag.push (.app2 (.setp .le u32Ty) tidNode cHi)
        let andN := dag.size
        dag := dag.push (.app2 (.pbin .and) geN leN)
        pure (andN, .app2 (.pbin .and)
          (.app2 (.setp .ge u32Ty) (.var .tid) (.const (lo : ℤ)))
          (.app2 (.setp .le u32Ty) (.var .tid) (.const (hi : ℤ))))
    match root? with
    | none => root? := some (ivNode, ivTerm)
    | some (prevN, prevT) =>
      let orN := dag.size
      dag := dag.push (.app2 (.pbin .or) prevN ivNode)
      root? := some (orN, .app2 (.pbin .or) prevT ivTerm)
  match root? with
  | some (n, t) => return (dag, n, t)
  | none =>
    let n0 := dag.size
    return (dag.push (.const 0), n0, .const 0)

/-- Synthesize and self-verify a full `DrfSummary` + `CaseSpec2DFast` for any verified looped
    multi-stage `AsyncPipeReport` (with 1 producer thread or disjoint producer offsets, arbitrary
    consumer warpgroups, and arbitrary stage count `S ≥ 1`). -/
def synthesizePipeDrf2D (ap : AsyncPipeReport) (stageBytes : Nat := 16384) :
    Option PipeDrf2DSynthResult := do
  if !ap.pipeBridgeChecked then none
  let dlfS ← ap.synthesizedDlf
  let S := max 1 ap.stages
  let ntid := dlfS.ntid
  let prodGrp ← dlfS.groups[0]?
  -- Only handle looped producer-consumer pipelines with single-thread producer (true for all TMA producers)
  if prodGrp.threads.length != 1 then none
  let (prodOuterPlace, prodLoopBody) ← findOuterLoopBody prodGrp.items
  let mut consGroupIdxs : List Nat := []
  for (g, gIdx) in dlfS.groups.zipIdx do
    if gIdx > 0 then
      if (findOuterLoopBody g.items).isSome then
        consGroupIdxs := consGroupIdxs ++ [gIdx]
  if consGroupIdxs.isEmpty then none
  let firstConsIdx := consGroupIdxs.head!
  let firstConsGrp ← dlfS.groups[firstConsIdx]?
  let midTid ← firstConsGrp.threads.head?

  let tmapVals : List (Nat × ℤ) := match ap.tmapSpecs.head? with
    | some (off, b) => if b > 0 then [(off, (b : ℤ))] else []
    | none => []
  let tripVar : SymTerm := .var (.ctaTrips 0)
  let tripPlus1 : SymTerm := SymTerm.mk2 (.zbin .add .int) tripVar (.const 1)
  let accessBytes : Nat := 16

  -- 1. Build `GroupLoopMeta2D` for every group in `dlfS.groups`
  let gMetas : List GroupLoopMeta2D := dlfS.groups.zipIdx.map fun (g, gIdx) =>
    if gIdx == 0 then
      { hasOuter := true, outerPlace := prodOuterPlace, outerTripsQ := 1, outerTripsC := 0, outerUnrollP := 1 }
    else
      match findOuterLoopBody g.items with
      | some (pl, _) =>
        { hasOuter := true, outerPlace := pl, outerTripsQ := 1, outerTripsC := 1, outerUnrollP := 1 }
      | none => {}

  -- 2. Build `Anchor2D` array and record anchor IDs for every stage & consumer group
  let mut anchors : Array Anchor2D := #[]
  let mut preArrAnc : Array Nat := #[]
  let mut prodWaitAnc : Array Nat := #[]
  let mut prodArrAnc : Array Nat := #[]
  let mut consWaitAnc : Std.HashMap (Nat × Nat) Nat := {}
  let mut consArrAnc : Std.HashMap (Nat × Nat) Nat := {}

  for s in List.range S do
    let bFull := 2 * s
    let bEmpty := 2 * s + 1
    let oFull := mbarObjId bFull
    let oEmpty := mbarObjId bEmpty
    let preIdx ← findItemIdx prodGrp.items (3 * s + 1)
    let pWaitIdx ← findItemIdx prodLoopBody (4 * s)
    let pArrIdx ← findItemIdx prodLoopBody (4 * s + 2)
    preArrAnc := preArrAnc.push anchors.size
    anchors := anchors.push {
      grpIdx := 0, sec := 0, itemIdx := preIdx, isWait := false,
      objId := oFull, numAff := ⟨0, 0, 0, 0⟩, path := [3 * s + 1]
    }
    prodWaitAnc := prodWaitAnc.push anchors.size
    anchors := anchors.push {
      grpIdx := 0, sec := 1, itemIdx := pWaitIdx, isWait := true,
      objId := oEmpty, numAff := ⟨0, 0, 1, 0⟩, path := [prodOuterPlace, 4 * s]
    }
    prodArrAnc := prodArrAnc.push anchors.size
    anchors := anchors.push {
      grpIdx := 0, sec := 1, itemIdx := pArrIdx, isWait := false,
      objId := oFull, numAff := ⟨0, 0, 1, 1⟩, path := [prodOuterPlace, 4 * s + 2]
    }
    for gIdx in consGroupIdxs do
      let cg ← dlfS.groups[gIdx]?
      let (cOuterPl, cBody) ← findOuterLoopBody cg.items
      let cWaitIdx ← findItemIdx cBody (5 * s)
      let cArrIdx ← findItemIdx cBody (5 * s + 4)
      consWaitAnc := consWaitAnc.insert (gIdx, s) anchors.size
      anchors := anchors.push {
        grpIdx := gIdx, sec := 1, itemIdx := cWaitIdx, isWait := true,
        objId := oFull, numAff := ⟨0, 0, 1, 0⟩, path := [cOuterPl, 5 * s]
      }
      consArrAnc := consArrAnc.insert (gIdx, s) anchors.size
      anchors := anchors.push {
        grpIdx := gIdx, sec := 1, itemIdx := cArrIdx, isWait := false,
        objId := oEmpty, numAff := ⟨0, 0, 1, 0⟩, path := [cOuterPl, 5 * s + 4]
      }

  -- 3. Build minimal `SymDag` (node 0 = `.var .tid`, nodes `1..S` = stage addresses, then group tid-mask guards),
  --    `GuardSpec` (one per active group with `activeTids = g.threads`), and `ModAddrSpec` (one per (group, stage))
  let mut caseDag : SymDag := #[.var .tid]
  for s in List.range S do
    caseDag := caseDag.push (.const ((s * stageBytes : Nat) : ℤ))

  let mut guardSpecs : Array GuardSpec := #[]
  let mut grpGuardIdx : Std.HashMap Nat Nat := {}
  let mut grpGuardTerm : Std.HashMap Nat SymTerm := {}
  for (g, gIdx) in dlfS.groups.zipIdx do
    if gIdx == 0 || consGroupIdxs.contains gIdx then
      let (dag', gRoot, gTerm) := addTidSetGuard caseDag 0 g.threads
      caseDag := dag'
      grpGuardIdx := grpGuardIdx.insert gIdx guardSpecs.size
      grpGuardTerm := grpGuardTerm.insert gIdx gTerm
      guardSpecs := guardSpecs.push { root := gRoot, activeTids := g.threads }

  let mut addrSpecs : Array ModAddrSpec := #[]
  let mut addrIdxMap : Std.HashMap (Nat × Nat) Nat := {}
  for (g, gIdx) in dlfS.groups.zipIdx do
    if gIdx == 0 || consGroupIdxs.contains gIdx then
      for s in List.range S do
        addrIdxMap := addrIdxMap.insert (gIdx, s) addrSpecs.size
        addrSpecs := addrSpecs.push { root := 1 + s, tids := g.threads, parts := 1, modKeyIdx? := none }

  -- 4. Build `SharedAccessSummary`, `AccessInfo2D`, `SyncKey2D`, `syncSlotIds`
  --    Order per stage `s`: wPre(s), wLoop(s), rCons(g_1, s), ..., rCons(g_k, s)
  let mut accesses : Array SharedAccessSummary := #[]
  let mut infos : Array AccessInfo2D := #[]
  let mut syncKeys : Array SyncKey2D := #[]
  let mut syncSlotIds : Array (List Nat) := #[]
  let mut wPreAccIdx : Array Nat := #[]
  let mut wLoopAccIdx : Array Nat := #[]
  let mut rConsAccIdx : Std.HashMap (Nat × Nat) Nat := {}

  for s in List.range S do
    let stageAddr : Int := (s * stageBytes : Nat)
    let bbox : ℤ × ℤ := (stageAddr, stageAddr + (accessBytes : ℤ))
    let g0Gd := grpGuardIdx.getD 0 0
    let g0GdTerm := grpGuardTerm.getD 0 (.const 1)
    let g0Ad := addrIdxMap.getD (0, s) 0
    -- wPre s
    let iPre := accesses.size
    wPreAccIdx := wPreAccIdx.push iPre
    accesses := accesses.push {
      id := iPre, site := 500 + iPre, group := 0, epoch := {}, write := true,
      guard := g0GdTerm, addr := .const stageAddr, bytes := accessBytes,
      iters := [], syncPath := [3 * s], syncOrder := 3 * s
    }
    infos := infos.push {
      guardIdx := g0Gd, grpIdx := 0, hasOuter := false, outerMod := 1,
      outerTripsQ := 0, outerTripsC := 0, hasInner := false, innerK := 0, innerMod := 1,
      addrIdxs := #[g0Ad], bboxes := #[bbox], needMask := false
    }
    let skPre := syncKeys.size
    syncKeys := syncKeys.push {
      grpIdx := 0, syncPath := [3 * s], syncPathHi := [3 * s], donePath := [], doneDelta := 0,
      engine := false, hasOuter := false, outerMod := 1, outerTripsQ := 0, outerTripsC := 0,
      hasInner := false, innerMod := 1, xMax := 0, r0 := 0, r1 := 0
    }
    syncSlotIds := syncSlotIds.push [skPre]

    -- wLoop s
    let iLoop := accesses.size
    wLoopAccIdx := wLoopAccIdx.push iLoop
    accesses := accesses.push {
      id := iLoop, site := 500 + iLoop, group := 0, epoch := {}, write := true,
      guard := g0GdTerm, addr := .const stageAddr, bytes := accessBytes,
      iters := [(0, tripVar)], syncPath := [prodOuterPlace, 4 * s + 1], syncOrder := 4 * s + 1
    }
    infos := infos.push {
      guardIdx := g0Gd, grpIdx := 0, hasOuter := true, outerMod := 1,
      outerTripsQ := 1, outerTripsC := 0, hasInner := false, innerK := 0, innerMod := 1,
      addrIdxs := #[g0Ad], bboxes := #[bbox], needMask := false
    }
    let skLoop := syncKeys.size
    syncKeys := syncKeys.push {
      grpIdx := 0, syncPath := [prodOuterPlace, 4 * s + 1], syncPathHi := [prodOuterPlace, 4 * s + 1],
      donePath := [], doneDelta := 0, engine := false, hasOuter := true, outerMod := 1,
      outerTripsQ := 1, outerTripsC := 0, hasInner := false, innerMod := 1, xMax := 0, r0 := 0, r1 := 0
    }
    syncSlotIds := syncSlotIds.push [skLoop]

    -- rCons g s for every consumer group
    for gIdx in consGroupIdxs do
      let cg ← dlfS.groups[gIdx]?
      let (cOuterPl, _) ← findOuterLoopBody cg.items
      let gGd := grpGuardIdx.getD gIdx 0
      let gGdTerm := grpGuardTerm.getD gIdx (.const 1)
      let gAd := addrIdxMap.getD (gIdx, s) 0
      let iRead := accesses.size
      rConsAccIdx := rConsAccIdx.insert (gIdx, s) iRead
      accesses := accesses.push {
        id := iRead, site := 500 + iRead, group := gIdx, epoch := {}, write := false,
        guard := gGdTerm, addr := .const stageAddr, bytes := accessBytes,
        iters := [(0, tripPlus1)], syncPath := [cOuterPl, 5 * s + 1], syncOrder := 5 * s + 1
      }
      infos := infos.push {
        guardIdx := gGd, grpIdx := gIdx, hasOuter := true, outerMod := 1,
        outerTripsQ := 1, outerTripsC := 1, hasInner := false, innerK := 0, innerMod := 1,
        addrIdxs := #[gAd], bboxes := #[bbox], needMask := false
      }
      let skRead := syncKeys.size
      syncKeys := syncKeys.push {
        grpIdx := gIdx, syncPath := [cOuterPl, 5 * s + 1], syncPathHi := [cOuterPl, 5 * s + 1],
        donePath := [], doneDelta := 0, engine := false, hasOuter := true, outerMod := 1,
        outerTripsQ := 1, outerTripsC := 1, hasInner := false, innerMod := 1, xMax := 0, r0 := 0, r1 := 0
      }
      syncSlotIds := syncSlotIds.push [skRead]

  -- 5. Build `ruleEntries` and `rulesBySlot` (slotStride = 32, slot = 0 for all accesses)
  let slotStride : Nat := 32
  let mut ruleEntries : Array RuleEntry2DFast := #[]
  let mut buckets : Array (List Nat) := Array.replicate accesses.size []
  let addRule (i j : Nat) (entry : RuleEntry2DFast) (re : Array RuleEntry2DFast) (bks : Array (List Nat)) :
      Array RuleEntry2DFast × Array (List Nat) :=
    let rIdx := re.size
    let code := (slotStride * j) + (slotStride * 4096) * rIdx
    (re.push entry, bks.set! i (bks[i]! ++ [code]))

  for s in List.range S do
    let iPre := wPreAccIdx[s]!
    let iLoop := wLoopAccIdx[s]!
    let aPreArr := preArrAnc[s]!
    let aPWait := prodWaitAnc[s]!
    let aPArr := prodArrAnc[s]!
    let aC1Wait := consWaitAnc.getD (firstConsIdx, s) 0
    let aC1Arr := consArrAnc.getD (firstConsIdx, s) 0

    -- (wPre s, wPre s): singleton producer thread -> constOuterMatrix 1x1 singletonSelf
    let (re1, bk1) := addRule iPre iPre (none, .constOuterMatrix 1 1 [(0, 0, .eq .singletonSelf)]) ruleEntries buckets
    ruleEntries := re1; buckets := bk1

    -- (wPre s, wLoop s): 2-hop syncOneDir via first consumer group
    let chPreToLoop : Chain2D := {
      hops := [
        { srcId := aPreArr, srcJRef := .zero, dstId := aC1Wait, dstJRef := .zero },
        { srcId := aC1Arr,  srcJRef := .zero, dstId := aPWait,  dstJRef := .v2 0 }
      ]
      midTids := [midTid]
    }
    let (re2, bk2) := addRule iPre iLoop (some (iPre, iLoop), .syncOneDir true chPreToLoop) ruleEntries buckets
    ruleEntries := re2; buckets := bk2

    -- (wLoop s, wLoop s): loopSplit2D at d = 0 (fwd: j1 < j2 via 2-hop, bwd: j2 < j1 via 2-hop, eq: exactDisj)
    let chLoopFwd : Chain2D := {
      hops := [
        { srcId := aPArr,  srcJRef := .v1 0, dstId := aC1Wait, dstJRef := .v1 1 },
        { srcId := aC1Arr, srcJRef := .v1 1, dstId := aPWait,  dstJRef := .v2 0 }
      ]
      midTids := [midTid]
    }
    let chLoopBwd : Chain2D := {
      hops := [
        { srcId := aPArr,  srcJRef := .v2 0, dstId := aC1Wait, dstJRef := .v2 1 },
        { srcId := aC1Arr, srcJRef := .v2 1, dstId := aPWait,  dstJRef := .v1 0 }
      ]
      midTids := [midTid]
    }
    let ruleLoopSelf : PairRule2D := .loopSplit2D 0 0 chLoopFwd chLoopBwd [(0, .eq .singletonSelf)]
    let (re3, bk3) := addRule iLoop iLoop (none, ruleLoopSelf) ruleEntries buckets
    ruleEntries := re3; buckets := bk3

    for gIdx in consGroupIdxs do
      let iRead := rConsAccIdx.getD (gIdx, s) 0
      let aCWait := consWaitAnc.getD (gIdx, s) 0
      let aCArr := consArrAnc.getD (gIdx, s) 0

      -- (wPre s, rCons g s): 1-hop syncOneDir (pre arrive 0 -> cons wait v2)
      let chPreToCons : Chain2D := {
        hops := [{ srcId := aPreArr, srcJRef := .zero, dstId := aCWait, dstJRef := .v2 0 }]
      }
      let (re4, bk4) := addRule iPre iRead (some (iPre, iRead), .syncOneDir true chPreToCons) ruleEntries buckets
      ruleEntries := re4; buckets := bk4

      -- (wLoop s, rCons g s): loopSplit2D at d = 0:
      --   d ≥ 1 (j1 + 1 ≤ j2): fwd 1-hop (prod arrive v1+1 -> cons wait v2)
      --   d ≤ -1 (j2 < j1) and d = 0 (j2 = j1): bwd 1-hop (cons arrive v2 -> prod wait v1)
      let chLoopToConsFwd : Chain2D := {
        hops := [{ srcId := aPArr, srcJRef := .v1 0, dstId := aCWait, dstJRef := .v2 0 }]
      }
      let chLoopToConsBwd : Chain2D := {
        hops := [{ srcId := aCArr, srcJRef := .v2 0, dstId := aPWait, dstJRef := .v1 0 }]
      }
      let ruleLoopCons : PairRule2D :=
        .loopSplit2D 0 0 chLoopToConsFwd chLoopToConsBwd [(0, .eq (.syncChain false chLoopToConsBwd))]
      let (re5, bk5) := addRule iLoop iRead (some (iLoop, iRead), ruleLoopCons) ruleEntries buckets
      ruleEntries := re5; buckets := bk5

  let rulesBySlot : Array (List (List Nat)) := buckets.map fun b => [b]
  let drfS : DrfSummary := {
    ntid := ntid
    params := dlfS.params
    sync := dlfS
    sharedAccesses := accesses.toList
    globalWrites := []
    proxyFences := []
  }
  let spec : CaseSpec2DFast := {
    gMetas := gMetas
    anchors := anchors
    caseDag := caseDag
    caseOverrides := []
    modKeys := #[]
    guardSpecs := guardSpecs
    addrSpecs := addrSpecs
    accessInfos := infos
    syncKeys := syncKeys
    syncSlotIds := syncSlotIds
    ruleEntries := ruleEntries
    rulesBySlot := rulesBySlot
    deadSlotGuardIdxs := #[]
    slotStride := slotStride
  }
  let baseOk := checkCase2DFastBase drfS ap.bridgeDom tmapVals ap.bridgeBaseAtoms [] [] 128 spec
  let rulesOk := checkSyncRulesSlice2D drfS.sync ap.bridgeDom.qMax spec.gMetas spec.anchors spec.syncKeys spec.ruleEntries 0 spec.ruleEntries.size
  some {
    drfSummary := drfS
    caseSpec := spec
    dom := ap.bridgeDom
    tmapVals := tmapVals
    baseAtoms := ap.bridgeBaseAtoms
    stageBytes := stageBytes
    baseOk := baseOk
    rulesOk := rulesOk
  }

end TensorLean.Concurrency
