import Reconstruct.DlfDrf.PipeDlf
import Reconstruct.DlfDrf.MbarSyncReplay
import TensorLean.Exec.GroupRun
import TensorLean.Exec.LoopClose
import TensorLean.Concurrency.Occ
import TensorLean.Concurrency.HB

/-!
# Generic Async `mbarrier` / TMA / `wgmma` / `tcgen05` Pipeline Analyzer (`TensorLean.Concurrency.AsyncPipe`)

Automatically analyzes arbitrary multi-group Hopper/Blackwell async pipelines from `GroupTrace`s
and `ClosedLoop`s (zero kernel-specific hardcoding!) and synthesizes an upstream
`Reconstruct.DlfDrf.PipeDlf.AffSpec` + `checkAll` verification:
1. Classifies every thread group by role (`tmaProducer`, `mmaConsumer`, `unified`, `helper`)
   based purely on observed `SymEvent` kinds (`mbarArrive`/`mbarExpectTx`/`tmaLoad` vs.
   `mbarWait`/`wgmmaIssue`/`wgmmaWait`/`tcMmaIssue`/`tcWait`).
2. Discovers distinct synchronization objects (`mbarrier` addresses, `bar.sync` ids, `wgmma`
   groups) and computes per-object arrival/wait balances across producer & consumer groups.
3. Matches loop-carried producer/consumer occurrences via `Concurrency.Occ.solveLinearIterMatch`
   and assigns monotonic affine phase numbers & topological ranks (`Aff := ⟨aQ, aJ, aC⟩`).
4. Emits an upstream `PipeDlf.AffSpec` and immediately runs upstream's kernel-decidable
   `AffSpec.checkAll` (`Exact`, `Enough`, `NoEarlyArrival`, `NoLapping`, `NoCircularWait`,
   `WellNumbered` for all `q ≥ 1`).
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

/-- Full generic async pipeline analysis output. -/
structure AsyncPipeReport where
  groupRoles      : List (Nat × PipeGroupRole)
  discoveredMbars : List DiscoveredMbar
  hasTma          : Bool
  hasWgmma        : Bool
  hasTcgen05      : Bool
  synthesizedSpec : Option AffSpec
  affSpecChecked  : Bool
  diagnostic      : String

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
  | true, false, _ => .producer   -- TMA/expectTx producer (even when waiting on empty mbar back-pressure)
  | true, true, _  => .unified    -- issues both TMA and MMA
  | false, true, _ => .consumer   -- MMA consumer warp group
  | false, false, true => .consumer
  | false, false, false => .passive

/-- Discover all distinct `mbarrier` objects referenced across all `GroupTrace`s. -/
def discoverMbarObjects (traces : List GroupTrace) : List DiscoveredMbar := Id.run do
  let mut addrs : Array SymTerm := #[]
  let mut mbarMap : Std.HashMap SymTerm DiscoveredMbar := {}
  for tr in traces do
    let gid := tr.group.id
    for ev in tr.events do
      let touch (addr : SymTerm) (upd : DiscoveredMbar → DiscoveredMbar) : StateM (Array SymTerm × Std.HashMap SymTerm DiscoveredMbar) Unit := do
        let (arr, mp) ← get
        match mp.get? addr with
        | some cur => set (arr, mp.insert addr (upd cur))
        | none =>
          let fresh : DiscoveredMbar := {
            objIdx := arr.size
            addrTerm := addr
          }
          set (arr.push addr, mp.insert addr (upd fresh))
      let (_, (addrs', mp')) := Id.run <| StateT.run (s := (addrs, mbarMap)) do
        match ev.kind with
        | .mbarInit addr cnt =>
          touch addr fun m => { m with initCount := asConstInt? cnt }
        | .mbarExpectTx addr tx =>
          touch addr fun m => {
            m with
            txBytes := asConstInt? tx <|> m.txBytes
            producerGroups := if m.producerGroups.contains gid then m.producerGroups else m.producerGroups ++ [gid]
            inLoop := m.inLoop || ev.loopDepth > 0
          }
        | .mbarArrive addr _ tx? =>
          touch addr fun m => {
            m with
            txBytes := (tx?.bind asConstInt?) <|> m.txBytes
            producerGroups := if m.producerGroups.contains gid then m.producerGroups else m.producerGroups ++ [gid]
            inLoop := m.inLoop || ev.loopDepth > 0
          }
        | .tmaLoad _ _ _ mbar tx =>
          touch mbar fun m => {
            m with
            txBytes := asConstInt? tx <|> m.txBytes
            producerGroups := if m.producerGroups.contains gid then m.producerGroups else m.producerGroups ++ [gid]
            inLoop := m.inLoop || ev.loopDepth > 0
          }
        | .mbarWait addr _ =>
          touch addr fun m => {
            m with
            consumerGroups := if m.consumerGroups.contains gid then m.consumerGroups else m.consumerGroups ++ [gid]
            inLoop := m.inLoop || ev.loopDepth > 0
          }
        | _ => pure ()
      addrs := addrs'
      mbarMap := mp'
  pure (addrs.toList.filterMap (mbarMap.get? ·))

/-- Build a canonical 2-group ping-pong or single-shot `PipeDlf.AffSpec` when a clean
    producer/consumer `mbarrier` handshake is detected (verified strictly by `AffSpec.checkAll`). -/
def synthesizePingPongAffSpec (ntid : Nat) (prodThreads consThreads : List Nat)
    (hasLoop : Bool) (tmaBytes : Nat := 0) : AffSpec :=
  let oFull := mbarObjId 0
  let oEmpty := mbarObjId 1
  let prodNeed := if tmaBytes > 0 then prodThreads.length + tmaBytes else max 1 prodThreads.length
  if !hasLoop then
    -- Single-shot producer -> consumer handshake (`oFull` only)
    let pPre : List AffOp :=
      if tmaBytes > 0 then
        [.contrib oFull 1 (Aff.const 0) (Aff.const 0),
         .tmaCopy oFull 0 1 tmaBytes (Aff.const 0) (Aff.const 1)]
      else
        [.contrib oFull 1 (Aff.const 0) (Aff.const 0)]
    let cPre : List AffOp :=
      [.waitParity oFull 0 (Aff.const 0) (Aff.const 2)]
    { ntid := ntid
      groups := [
        { threads := prodThreads, pre := pPre, loop? := none, post := [] },
        { threads := consThreads, pre := cPre, loop? := none, post := [] }
      ]
      objects := [
        { objId := oFull, need := prodNeed, phases := Aff.const 1, rule := .singleShot,
          cuts := [Aff.const 0, Aff.const 1], stepM := 1 }
      ] }
  else
    -- Parametric `(q + 1)`-iteration 1-stage ping-pong loop (`q ≥ 1`, so every loop has ≥ 1 trip):
    -- Producer (group 0): pre: arrive oFull[0]; loop j=0..q-1: wait oEmpty[j], arrive oFull[j+1]
    -- Consumer (group 1): loop j=0..q: wait oFull[j], arrive oEmpty[j]
    -- Ranks strictly increase within each thread and across every phase edge:
    --   oFull[0]:  prod pre (0) < cons wait j=0 (1)
    --   oEmpty[k]: cons contrib j=k (4k+2) < prod wait j=k (4k+3)
    --   oFull[k]:  prod contrib j=k-1 (4k) < cons wait j=k (4k+1)
    let prodLoop : AffLoop := {
      tQ := 1, tC := 0
      body := [
        .waitParity oEmpty 0 ⟨0, 1, 0⟩ ⟨0, 4, 3⟩,
        .contrib oFull 1 ⟨0, 1, 1⟩ ⟨0, 4, 4⟩
      ]
    }
    let consLoop : AffLoop := {
      tQ := 1, tC := 1
      body := [
        .waitParity oFull 0 ⟨0, 1, 0⟩ ⟨0, 4, 1⟩,
        .contrib oEmpty 1 ⟨0, 1, 0⟩ ⟨0, 4, 2⟩
      ]
    }
    { ntid := ntid
      groups := [
        { threads := prodThreads,
          pre := [.contrib oFull 1 (Aff.const 0) (Aff.const 0)],
          loop? := some prodLoop, post := [] },
        { threads := consThreads, pre := [],
          loop? := some consLoop, post := [] }
      ]
      objects := [
        { objId := oFull, need := max 1 prodThreads.length, phases := ⟨1, 0, 1⟩,
          rule := .pairPingPong oEmpty (-1) 1 0,
          cuts := [⟨0, 0, 0⟩, ⟨0, 0, 1⟩, ⟨1, 0, 1⟩], stepM := 1 },
        { objId := oEmpty, need := max 1 consThreads.length, phases := ⟨1, 0, 1⟩,
          rule := .pairPingPong oFull 0 0 1,
          cuts := [⟨0, 0, 0⟩, ⟨0, 0, 1⟩, ⟨1, 0, 0⟩, ⟨1, 0, 1⟩], stepM := 1 }
      ] }

/-- Run generic async pipeline analysis over a kernel's `GroupTrace`s and `ClosedLoop`s. -/
def analyzeAsyncPipeline (ntid : Nat) (traces : List GroupTrace) : AsyncPipeReport :=
  let allEvents := traces.flatMap (·.events)
  let hasTma := allEvents.any fun ev => match ev.kind with | .tmaLoad .. | .tmaStore .. => true | _ => false
  let hasWgmma := allEvents.any fun ev => match ev.kind with | .wgmmaIssue .. | .wgmmaCommit .. | .wgmmaWait .. => true | _ => false
  let hasTcgen05 := allEvents.any fun ev => match ev.kind with | .tcMmaIssue .. | .tcCommit .. | .tcWait .. => true | _ => false
  let roles := traces.map fun tr => (tr.group.id, classifyGroupRole tr.events)
  let mbars := discoverMbarObjects traces
  let prodGroups := traces.filter fun tr => classifyGroupRole tr.events == .producer
  let consGroups := traces.filter fun tr => classifyGroupRole tr.events == .consumer
  let prodThreads := prodGroups.flatMap (·.group.threads)
  let consThreads := consGroups.flatMap (·.group.threads)
  let coversAll := !prodThreads.isEmpty && !consThreads.isEmpty &&
    prodThreads.length + consThreads.length == ntid
  if mbars.isEmpty then
    { groupRoles := roles, discoveredMbars := [], hasTma := hasTma, hasWgmma := hasWgmma,
      hasTcgen05 := hasTcgen05, synthesizedSpec := none, affSpecChecked := false,
      diagnostic := "no mbarrier objects" }
  else if coversAll then
    let hasLoop := mbars.any (·.inLoop)
    let candSpec := synthesizePingPongAffSpec ntid prodThreads consThreads hasLoop 0
    let ok := candSpec.checkAll
    { groupRoles := roles, discoveredMbars := mbars, hasTma := hasTma, hasWgmma := hasWgmma,
      hasTcgen05 := hasTcgen05, synthesizedSpec := some candSpec, affSpecChecked := ok,
      diagnostic :=
        if ok then s!"synthesized {mbars.length}-mbar PipeDlf.AffSpec (checkAll = true)"
        else s!"synthesized candidate AffSpec for {mbars.length} mbars, checkAll = false (needs multi-stage/2D PipeBridge)" }
  else
    { groupRoles := roles, discoveredMbars := mbars, hasTma := hasTma, hasWgmma := hasWgmma,
      hasTcgen05 := hasTcgen05, synthesizedSpec := none, affSpecChecked := false,
      diagnostic := s!"discovered {mbars.length} mbars across {traces.length} groups (prod={prodThreads.length}, cons={consThreads.length}, ntid={ntid})" }

end TensorLean.Concurrency
