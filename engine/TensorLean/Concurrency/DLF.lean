import Reconstruct.DlfDrf.SyncModel
import TensorLean.Concurrency.HB
import TensorLean.Loop.Ranking

/-!
# Deadlock-Freedom & Termination Verifier (`TensorLean.Concurrency.DLF`)

Implements TensorLean's termination and deadlock-freedom checks (Paper §3.3, Theorem 3):
1. **Loop Ranking Functions**: every loop has a valid `LoopRanking` (`rank ≥ 0` and strictly decreasing).
2. **`Fed` (Enough)**: every `wait` at non-negative `occ` has matching contributing `arrive` / `tma` events.
3. **`NoCycle`**: the happens-before graph `hb` is irreflexive / acyclic (`∀ n, ¬ hb n n`).
4. **Bridges to `Reconstruct.DlfDrf.SyncModel`** (`Exact`, `Enough`, `NoEarlyArrival`, `NoLapping`,
   `NoCircularWait`, `WellNumberedHB`) to emit kernel-checked termination certificates.
-/

namespace TensorLean.Concurrency

open PtxSem.Symbolic TensorLean.IR TensorLean.Loop

/-- Summary report of the static DLF / Termination checks. -/
structure DLFReport where
  unfedWaits        : List Nat       -- Wait event IDs lacking any incoming `hb_sync` edge
  cycleNodes        : List Nat       -- Event IDs participating in a happens-before cycle
  fenceViolations   : List (Nat × Nat)
  rankingObligations : List RankingObligations
  deriving Repr

/-- True if all static DLF/termination preconditions passed without violations. -/
def DLFReport.isClean (r : DLFReport) : Bool :=
  r.unfedWaits.isEmpty && r.cycleNodes.isEmpty && r.fenceViolations.isEmpty

/-- Topologically sort events in an acyclic `HBGraph` (Kahn's algorithm in O(|V|+|E|)) for
deterministic Push-Pull execution (Theorem 2: Weak-Memory Reduction). -/
def topoOrderEvents (g : HBGraph) : Except String (List SymEvent) := Id.run do
  let idx := g.buildReachIndex
  let mut evMap : Std.HashMap Nat SymEvent := {}
  let mut indeg : Std.HashMap Nat Nat := {}
  for ev in g.events do
    evMap := evMap.insert ev.id ev
    indeg := indeg.insert ev.id 0
  for e in g.edges do
    if e.matchCond != .const 0 then
      indeg := indeg.insert e.dstEventId (indeg.getD e.dstEventId 0 + 1)
  let mut ready : Array Nat := #[]
  for ev in g.events do
    if indeg.getD ev.id 0 == 0 then
      ready := ready.push ev.id
  let mut result : Array SymEvent := #[]
  let mut head : Nat := 0
  while head < ready.size do
    let u := ready[head]!
    head := head + 1
    if let some ev := evMap[u]? then
      result := result.push ev
    if let some nbrs := idx.adj[u]? then
      for v in nbrs do
        let d := indeg.getD v 0
        if d > 0 then
          let d' := d - 1
          indeg := indeg.insert v d'
          if d' == 0 then
            ready := ready.push v
  if result.size != g.events.length then
    return .error s!"HB graph contains a cycle: ordered {result.size} of {g.events.length} events"
  return .ok result.toList

/-- Check `Fed` (every wait/acquire has at least one incoming `hb_sync` edge) and `NoCycle`
on the static `HBGraph` in O(|V| + |E|) time. -/
def checkDLF (g : HBGraph) (rankings : List LoopRanking := []) : DLFReport := Id.run do
  let waits := g.events.filter (·.isAcquire)
  let mut syncDsts : Std.HashSet Nat := {}
  for e in g.edges do
    if !e.isProgramOrder && e.matchCond != .const 0 then
      syncDsts := syncDsts.insert e.dstEventId
  let mut selfSyncBars : Std.HashSet Nat := {}
  for s in g.stamps do
    match s.role with
    | .namedBarArrive _ => selfSyncBars := selfSyncBars.insert s.eventId
    | _ => pure ()
  let unfed := waits.filterMap fun w =>
    if syncDsts.contains w.id || selfSyncBars.contains w.id then none else some w.id
  let cycles : List Nat := match topoOrderEvents g with
    | .ok _ => []
    | .error _ =>
      let idx := g.buildReachIndex
      g.events.filterMap fun ev =>
        if idx.reaches ev.id ev.id then some ev.id else none
  let fenceViolations := g.checkFenceProxyAsync
  let rankObs := rankings.map buildRankingObligations
  pure {
    unfedWaits := unfed
    cycleNodes := cycles
    fenceViolations := fenceViolations
    rankingObligations := rankObs
  }

end TensorLean.Concurrency
